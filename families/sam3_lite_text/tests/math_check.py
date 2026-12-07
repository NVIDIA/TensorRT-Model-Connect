# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FP32 vision, MobileCLIP and full prompt-conditioned segmentation boundaries."""


def check_stages(tmp_path):
    from dataclasses import replace

    import torch
    import tensorrt as trt
    from transformers import Sam3LiteTextConfig, Sam3LiteTextModel
    from safetensors.numpy import save_file
    from families.sam3_lite_text.engines import compile_vision, compile_core
    from families.sam3_lite_text.text_encoder import compile_text

    torch.set_num_threads(8)
    torch.manual_seed(427)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    c = Sam3LiteTextConfig(
        text_config=dict(
            model_type="sam3_lite_text_text_model",
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=4,
            num_attention_heads=4,
            projection_dim=32,
            max_position_embeddings=13,
            vocab_size=64,
            layer_scale_init_value=0.25,
            repmixer_kernel_size=3,
            use_repmixer_blocks=True,
        ),
        vision_config=dict(
            model_type="sam3_vision_model",
            backbone_config=dict(
                model_type="sam3_vit_model",
                hidden_size=32,
                intermediate_size=48,
                num_hidden_layers=2,
                num_attention_heads=4,
                image_size=84,
                pretrain_image_size=28,
                patch_size=14,
                window_size=2,
                global_attn_indexes=[1],
            ),
            fpn_hidden_size=32,
            backbone_feature_sizes=[[24, 24], [12, 12], [6, 6]],
        ),
        detr_encoder_config=dict(
            hidden_size=32,
            intermediate_size=64,
            num_layers=2,
            num_attention_heads=4,
            layer_norm_eps=1e-6,
        ),
        detr_decoder_config=dict(
            hidden_size=32,
            intermediate_size=64,
            num_layers=2,
            num_attention_heads=4,
            num_queries=5,
            layer_norm_eps=1e-6,
        ),
        geometry_encoder_config=dict(
            hidden_size=32,
            intermediate_size=64,
            num_layers=1,
            num_attention_heads=4,
            layer_norm_eps=1e-6,
        ),
        mask_decoder_config=dict(
            hidden_size=32, num_attention_heads=4, num_upsampling_stages=3, layer_norm_eps=1e-6
        ),
    )
    c._attn_implementation = "eager"
    m = Sam3LiteTextModel(c).eval()
    for module in m.text_encoder.modules():
        if isinstance(module, torch.nn.BatchNorm2d):
            module.running_mean.copy_(torch.randn_like(module.running_mean) * 0.2)
            module.running_var.copy_(torch.rand_like(module.running_var) + 0.5)
    weights = {k: v.detach().numpy().copy() for k, v in m.state_dict().items()}
    save_file(weights, tmp_path / "model.safetensors")
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))

    def make(plan):
        e = runtime.deserialize_cuda_engine(plan)
        assert e is not None
        return e, e.create_execution_context()

    ve = make(compile_vision(tmp_path, c.to_dict()))
    te = make(compile_text(weights, c.to_dict(), debug=True, length=8))
    ce = make(compile_core(tmp_path, c.to_dict(), text_length=8))

    def run(pair, source):
        e, ctx = pair
        v = {k: t.cuda().contiguous() for k, t in source.items()}
        for k, t in v.items():
            if -1 in e.get_tensor_shape(k):
                assert ctx.set_input_shape(k, tuple(t.shape)), k
        out = {}
        for i in range(e.num_io_tensors):
            name = e.get_tensor_name(i)
            if e.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
                shape = tuple(ctx.get_tensor_shape(name))
                assert all(dim >= 0 for dim in shape), (name, shape)
                out[name] = torch.empty(shape, device="cuda")
        v.update(out)
        for k, t in v.items():
            assert ctx.set_tensor_address(k, t.data_ptr())
        assert ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        return {k: t.cpu() for k, t in out.items()}

    def compare(a, b, name):
        print(name, float((a - b.cpu()).abs().max()), flush=True)
        torch.testing.assert_close(a, b.cpu(), atol=5e-5, rtol=5e-5)

    captured = {}

    def hook(name):
        def capture(_m, _a, r):
            captured[name] = r

        return capture

    for i, l in enumerate(m.text_encoder.layers):
        l.register_forward_hook(hook(f"text_layer_{i}"))
    m.cuda()
    with torch.inference_mode():
        pixels = torch.randn(1, 3, 84, 84, device="cuda")
        vision = m.get_vision_features(pixels)
        observed = run(ve, dict(pixel_values=pixels))
        for i in range(3):
            compare(
                observed[f"sam3_fpn_hidden_{i}"], vision.fpn_hidden_states[i], f"fpn-hidden-{i}"
            )
            compare(
                observed[f"sam3_fpn_position_{i}"],
                vision.fpn_position_encoding[i],
                f"fpn-position-{i}",
            )
        for count, feature_scale in ((3, 1.0), (7, 1.0), (7, 0.01)):
            ids = torch.arange(8, device="cuda")[None] + 3
            mask = torch.zeros_like(ids)
            mask[:, :count] = 1
            text = m.get_text_features(ids, mask)
            values = run(te, dict(input_ids=ids.int(), attention_mask=mask.int()))
            for i in range(4):
                compare(values[f"text_layer_{i}"], captured[f"text_layer_{i}"], f"text-{i}-{count}")
            compare(values["text_hidden"], text.last_hidden_state, f"text-hidden-{count}")
            compare(values["sam3_text_features"], text.pooler_output, f"text-features-{count}")
            # Low-variance core inputs make the norm epsilon observable.
            core_vision = replace(
                vision, fpn_hidden_states=tuple(v * feature_scale for v in vision.fpn_hidden_states)
            )
            expected = m(vision_embeds=core_vision, input_ids=ids, attention_mask=mask)
            source = {
                k: v * feature_scale if k.startswith("sam3_fpn_hidden_") else v
                for k, v in observed.items()
            }
            source.update(
                sam3_text_features=values["sam3_text_features"],
                sam3_text_attention_mask=mask.int(),
                sam3_geometry_prompt_mask=torch.zeros(1, 1, dtype=torch.int32),
            )
            actual = run(ce, source)
            for name in ["pred_logits", "pred_boxes", "pred_masks", "presence_logits"]:
                compare(actual[name], getattr(expected, name), f"{name}-{count}-{feature_scale}")
