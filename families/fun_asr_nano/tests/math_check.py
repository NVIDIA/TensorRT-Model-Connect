# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Upstream SAN-M/FSMN, adaptor and Qwen3 audio-injection checks."""


def check_stages():
    import torch
    import tensorrt as trt
    from transformers import FunAsrNanoConfig, FunAsrNanoForConditionalGeneration
    from families.fun_asr_nano.model import compile_engine

    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(329)
    config = FunAsrNanoConfig(
        audio_config=dict(
            model_type="fun_asr_nano_encoder",
            hidden_size=16,
            num_attention_heads=4,
            num_hidden_layers=3,
            num_timestamp_prediction_layers=1,
            intermediate_size=24,
            num_mel_bins=4,
            num_stacked_frames=3,
            max_position_embeddings=128,
            fsmn_kernel_size=5,
        ),
        adaptor_config=dict(
            hidden_size=32,
            num_attention_heads=4,
            num_hidden_layers=2,
            intermediate_size=8,
            projector_hidden_size=64,
        ),
        text_config=dict(
            model_type="qwen3",
            hidden_size=32,
            head_dim=8,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_hidden_layers=2,
            intermediate_size=48,
            vocab_size=127,
            max_position_embeddings=128,
            rope_parameters={"rope_type": "default", "rope_theta": 1000000},
            tie_word_embeddings=True,
        ),
        audio_token_id=120,
    )
    # Match from_pretrained(attn_implementation="eager"), including the
    # adaptor configuration that is otherwise unset on direct construction.
    config._attn_implementation = "eager"
    config.audio_config._attn_implementation = "eager"
    config.adaptor_config._attn_implementation = "eager"
    config.text_config._attn_implementation = "eager"
    model = FunAsrNanoForConditionalGeneration(config).cuda().eval()
    weights = {k: v.detach().cpu().numpy().copy() for k, v in model.state_dict().items()}
    weights["lm_head.weight"] = weights["model.language_model.embed_tokens.weight"]
    expected = {}

    def hook(name):
        def capture(_m, _a, value):
            expected[name] = value[0] if isinstance(value, tuple) else value

        return capture

    for i, layer in enumerate(model.model.audio_tower.layers):
        layer.register_forward_hook(hook(f"encoder_{i}"))
    model.model.multi_modal_projector.linear_2.register_forward_hook(hook("projected"))
    for i, layer in enumerate(model.model.multi_modal_projector.layers):
        layer.register_forward_hook(hook(f"adaptor_{i}"))
    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)

    def make(mode):
        engine = runtime.deserialize_cuda_engine(
            compile_engine(weights, config.to_dict(), mode, frames=7, capacity=16, debug=True)
        )
        assert engine is not None
        return engine, engine.create_execution_context()

    def run(pair, inputs):
        engine, context = pair
        outputs = {}
        tensors = {k: v.cuda().contiguous() for k, v in inputs.items()}
        for i in range(engine.num_io_tensors):
            name = engine.get_tensor_name(i)
            if engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
                outputs[name] = torch.empty(
                    tuple(engine.get_tensor_shape(name)), device="cuda", dtype=torch.float32
                )
        tensors.update(outputs)
        for name, value in tensors.items():
            assert context.set_tensor_address(name, value.data_ptr())
        assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        return outputs

    def compare(actual, wanted, name):
        print(name, float((actual - wanted).abs().max()), flush=True)
        torch.testing.assert_close(actual, wanted, atol=5e-5, rtol=5e-5)

    audio, text = make("audio"), make("text")
    with torch.inference_mode():
        features = torch.randn(1, 7, 12, device="cuda")
        valid = torch.tensor([[1, 1, 1, 1, 1, 0, 0]], device="cuda")
        encoded = model.get_audio_features(features, valid)
        output = run(audio, dict(input_features=features, input_features_mask=valid.float()))
        scaled = (
            features * config.audio_config.hidden_size** 0.5
            + model.model.audio_tower.position_embeddings(features)
        )
        compare(output["audio_positions"], scaled, "audio_positions")
        for name, wanted in expected.items():
            compare(output[name], wanted, name)
        compare(output["audio_embeddings"][:, :5], encoded.pooler_output[None], "audio_embeddings")
        for i, layer in enumerate(model.model.language_model.layers):
            layer.register_forward_hook(hook(f"text_layer_{i}"))
        model.model.language_model.norm.register_forward_hook(hook("text_hidden"))
        ids = torch.randint(0, 100, (1, 16), device="cuda")
        ids[:, 3:8] = 120
        ids[:, 12:] = 0
        mask = torch.zeros(1, 16, device="cuda", dtype=torch.long)
        mask[:, :12] = 1
        result = model(
            input_ids=ids,
            input_features=features,
            input_features_mask=valid,
            attention_mask=mask,
            use_cache=False,
        )
        indices = torch.full((1, 16), -1, device="cuda", dtype=torch.int32)
        indices[:, 3:8] = torch.arange(5, device="cuda")
        causal = torch.full((1, 1, 16, 16), torch.finfo(torch.float32).min, device="cuda")
        for i in range(16):
            causal[:, :, i, : min(i + 1, 12)] = 0
        observed = run(
            text,
            dict(
                input_ids=ids.to(torch.int32),
                audio_indices=indices,
                audio_embeddings=output["audio_embeddings"][0],
                attention_mask=causal,
                last_position=torch.tensor([11], dtype=torch.int32, device="cuda"),
            ),
        )
        embedded = model.model.language_model.embed_tokens(ids)
        embedded[:, 3:8] = encoded.pooler_output[None]
        compare(observed["text_embeddings"], embedded, "text_embeddings")
        for name in ("text_layer_0", "text_layer_1", "text_hidden"):
            compare(observed[name][:, :12], expected[name][:, :12], name)
        compare(observed["logits"], result.logits[:, 11], "logits")
