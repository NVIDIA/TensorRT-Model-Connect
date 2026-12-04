# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""All multimodal encoder boundaries and cached T5 states versus upstream."""

def check_graph():
    import torch
    matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    cudnn_tf32 = torch.backends.cudnn.allow_tf32
    try:
        with torch.no_grad(), torch.random.fork_rng():
            _check_graph()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = matmul_tf32
        torch.backends.cudnn.allow_tf32 = cudnn_tf32

def _check_graph():
    import numpy as np
    import tensorrt as trt
    import torch
    from families.instructblip import model as owned
    from transformers import (InstructBlipConfig, InstructBlipForConditionalGeneration,
        InstructBlipQFormerConfig, InstructBlipVisionConfig, T5Config)

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(2052)
    vision = InstructBlipVisionConfig(hidden_size=24, intermediate_size=48, num_hidden_layers=2,
        num_attention_heads=4, image_size=16, patch_size=4, initializer_range=0.02)
    qformer = InstructBlipQFormerConfig(hidden_size=32, intermediate_size=48, num_hidden_layers=2,
        num_attention_heads=4, encoder_hidden_size=24, vocab_size=53, max_position_embeddings=32)
    text = T5Config(d_model=32, d_ff=48, d_kv=8, num_heads=4, num_layers=2, num_decoder_layers=2,
        vocab_size=71, feed_forward_proj='gated-gelu', dense_act_fn='gelu', tie_word_embeddings=False,
        scale_decoder_outputs=False, decoder_start_token_id=0, eos_token_id=1, pad_token_id=0)
    config = InstructBlipConfig(vision_config=vision.to_dict(), qformer_config=qformer.to_dict(),
        text_config=text.to_dict(), num_query_tokens=4, image_token_index=70)
    config._attn_implementation = 'eager'
    config.vision_config._attn_implementation = 'eager'
    config.text_config._attn_implementation = 'eager'
    model = InstructBlipForConditionalGeneration(config).eval()
    weights = {name: value.numpy() for name,value in model.state_dict().items()}
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    engines = {}
    cache_capacity = 32
    for mode in ('encoder','decoder'):
        plan = owned.compile_engine(config.to_dict(),weights,16,8,cache_capacity,mode,debug=True)
        engine = runtime.deserialize_cuda_engine(plan)
        assert engine is not None
        engines[mode] = (engine,engine.create_execution_context())
    model.cuda()

    def run(mode,inputs):
        engine,context = engines[mode]
        tensors=dict(inputs)
        for index in range(engine.num_io_tensors):
            name=engine.get_tensor_name(index)
            if engine.get_tensor_mode(name)==trt.TensorIOMode.OUTPUT:
                tensors[name]=torch.empty(tuple(engine.get_tensor_shape(name)),device='cuda',dtype=torch.float32)
        for name,tensor in tensors.items():
            assert context.set_tensor_address(name,tensor.data_ptr())
        assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        return {name:tensor for name,tensor in tensors.items() if name not in inputs}

    for seed in (19,47,19):
        rng=np.random.default_rng(seed)
        pixels=torch.from_numpy(rng.normal(0,0.5,(1,3,16,16)).astype(np.float32)).cuda()
        qids=torch.tensor(rng.integers(0,53,8),device='cuda',dtype=torch.int32)
        qmask=torch.tensor([1]*5+[0]*3,device='cuda',dtype=torch.float32)
        ids=torch.tensor(rng.integers(0,71,12),device='cuda',dtype=torch.int32)
        smask=torch.tensor([1]*9+[0]*7,device='cuda',dtype=torch.float32)
        actual=run('encoder',{'pixel_values':pixels,'qformer_ids':qids,'qformer_mask':qmask,'text_ids':ids,'source_mask':smask})
        with torch.inference_mode():
            image=model.vision_model(pixels).last_hidden_state
            qout=model.qformer(input_ids=qids[None].long(),attention_mask=torch.cat((torch.ones(1,4,device='cuda'),qmask[None]),dim=1),
                query_embeds=model.query_tokens,encoder_hidden_states=image).last_hidden_state[:,:4]
            projected=model.language_projection(qout)
            embed=torch.cat((projected,model.language_model.get_input_embeddings()(ids[None].long())),dim=1)
            hidden=model.language_model.get_encoder()(inputs_embeds=embed,attention_mask=smask[None]).last_hidden_state
        for name,expected in [('image_features',image),('query_features',projected),('encoder_hidden_state',hidden)]:
            torch.testing.assert_close(actual[name],expected[0],atol=5e-5,rtol=5e-5)
            print(seed,name,'matched',flush=True)
        state={}
        for layer in range(2):
            cross=model.language_model.decoder.block[layer].layer[1].EncDecAttention
            for name in ('k','v'):
                expected=getattr(cross,name)(hidden)[0]
                torch.testing.assert_close(actual[f'cross_{name}_{layer}'],expected,atol=5e-5,rtol=5e-5)
                state[f'cross_{name}_{layer}']=actual[f'cross_{name}_{layer}']
                state[f'past_{name}_{layer}']=torch.zeros(cache_capacity,32,device='cuda')
        # Include distances greater than 15 to exercise logarithmic T5 bias buckets.
        prefix = [0, *rng.integers(0, 71, 23).tolist()]
        for position,token in enumerate(prefix):
            current=run('decoder',{**state,'input_ids':torch.tensor([token],device='cuda',dtype=torch.int32),
                'position':torch.tensor([position],device='cuda',dtype=torch.int32),'source_mask':smask})
            with torch.inference_mode():
                expected=model.language_model(encoder_outputs=(hidden,),attention_mask=smask[None],
                    decoder_input_ids=torch.tensor([prefix[:position+1]],device='cuda'),use_cache=True)
            torch.testing.assert_close(current['logits'][0],expected.logits[0,-1],atol=5e-5,rtol=5e-5)
            for layer in range(2):
                for name,attribute in [('k','keys'),('v','values')]:
                    got=current[f'present_{name}_{layer}'][:position+1].reshape(position+1,4,8).permute(1,0,2)
                    cache=expected.past_key_values
                    if hasattr(cache,'self_attention_cache'):
                        reference=getattr(cache.self_attention_cache, 'key_cache' if name=='k' else 'value_cache')[layer][0]
                    else:
                        reference=cache[layer][0 if name=='k' else 1][0]
                    torch.testing.assert_close(got,reference,atol=5e-5,rtol=5e-5)
                    state[f'past_{name}_{layer}']=current[f'present_{name}_{layer}']
            print(seed,'decoder',position,'matched',flush=True)
    print('All encoder boundaries, cached logits, and KV states match.',flush=True)
