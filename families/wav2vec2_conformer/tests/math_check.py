# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare every logit at several dynamic lengths against an independent eager model."""


def check_math(precision="fp32"):
    import numpy as np
    import tensorrt as trt
    import torch
    from transformers import Wav2Vec2ConformerConfig, Wav2Vec2ConformerForCTC, Wav2Vec2FeatureExtractor
    from families.wav2vec2_conformer.model import compile_engine, feature_length, required_shapes

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(2037)
    config = Wav2Vec2ConformerConfig(hidden_size=16, intermediate_size=24, num_hidden_layers=2,
        num_attention_heads=2, conv_dim=(8, 16), conv_kernel=(5, 3), conv_stride=(2, 2), conv_bias=True,
        conv_depthwise_kernel_size=3, num_conv_pos_embeddings=4, num_conv_pos_embedding_groups=2,
        vocab_size=8, feat_extract_norm="layer", position_embeddings_type="rotary", hidden_act="swish",
        layer_norm_eps=1e-4, max_source_positions=32, mask_time_prob=0.0)
    reference = Wav2Vec2ConformerForCTC(config).cuda().eval()
    state = reference.state_dict()
    # Nontrivial running statistics also check inference batch normalization.
    with torch.no_grad():
        for layer in reference.wav2vec2_conformer.encoder.layers:
            layer.conv_module.batch_norm.running_mean.uniform_(-0.3, 0.3)
            layer.conv_module.batch_norm.running_var.uniform_(0.4, 1.6)
    weights = {name: state[name].float().cpu().numpy() for name in required_shapes(config.to_dict())}
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    engine = runtime.deserialize_cuda_engine(compile_engine(config.to_dict(), weights, 32, precision=precision))
    assert engine is not None
    context = engine.create_execution_context()
    processor = Wav2Vec2FeatureExtractor(do_normalize=True, sampling_rate=16000, return_attention_mask=True)
    for samples in (9, 53, 101, 133, 53):
        audio = np.random.default_rng(samples).normal(0.2, 0.3, samples).astype(np.float32)
        raw = torch.from_numpy(audio).cuda()
        assert context.set_input_shape("input_values", (samples,))
        shape = tuple(context.get_tensor_shape("logits"))
        assert shape == (feature_length(config.to_dict(), samples), 8)
        output = torch.empty(shape, dtype=torch.float32, device="cuda")
        assert context.set_tensor_address("input_values", raw.data_ptr())
        assert context.set_tensor_address("logits", output.data_ptr())
        assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        inputs = processor(audio, sampling_rate=16000, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            expected = reference(**inputs).logits[0]
        # fp16 keeps its norms in fp32; its rounding stays near 1e-3 of the logits.
        tolerance = 5e-5 if precision == "fp32" else 1e-2
        torch.testing.assert_close(output, expected, atol=tolerance, rtol=tolerance)
