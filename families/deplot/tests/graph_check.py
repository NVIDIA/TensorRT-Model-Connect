# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""All patch-encoder values, cross keys/values, and cached decoder states."""


def check_graph():
    import torch

    with torch.no_grad():
        _check_graph()


def _check_graph():
    import numpy as np
    import tensorrt as trt
    import torch
    from transformers import (
        Pix2StructConfig,
        Pix2StructTextConfig,
        Pix2StructVisionConfig,
        Pix2StructForConditionalGeneration,
    )

    from families.deplot import model as owned

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(2055)
    vision = Pix2StructVisionConfig(
        hidden_size=32,
        d_ff=48,
        d_kv=8,
        num_attention_heads=4,
        num_hidden_layers=2,
        patch_embed_hidden_size=48,
        seq_len=32,
        patch_size=4,
        layer_norm_eps=1e-5,
    )
    text = Pix2StructTextConfig(
        hidden_size=32,
        d_ff=48,
        d_kv=8,
        num_heads=4,
        num_layers=2,
        vocab_size=73,
        encoder_hidden_size=32,
        layer_norm_epsilon=1e-5,
        tie_word_embeddings=False,
    )
    config = Pix2StructConfig(text_config=text.to_dict(), vision_config=vision.to_dict())
    model = Pix2StructForConditionalGeneration(config).eval()
    weights = {name: value.numpy() for name, value in model.state_dict().items()}
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    engines = {}
    for mode in ("encoder", "decoder"):
        engine = runtime.deserialize_cuda_engine(
            owned.compile_engine(config.to_dict(), weights, 12, 12, mode, debug=True)
        )
        assert engine is not None
        engines[mode] = (engine, engine.create_execution_context())
    model.cuda()

    def run(mode, inputs):
        engine, context = engines[mode]
        tensors = dict(inputs)
        for index in range(engine.num_io_tensors):
            name = engine.get_tensor_name(index)
            if engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
                tensors[name] = torch.empty(
                    tuple(engine.get_tensor_shape(name)), device="cuda", dtype=torch.float32
                )
        for name, tensor in tensors.items():
            assert context.set_tensor_address(name, tensor.data_ptr())
        assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        return {name: tensor for name, tensor in tensors.items() if name not in inputs}

    for seed in (19, 47, 19):
        rng = np.random.default_rng(seed)
        patches = np.zeros((12, 50), dtype=np.float32)
        patches[:9, :2] = np.array([(row + 1, col + 1) for row in range(3) for col in range(3)])
        patches[:9, 2:] = rng.normal(0, 0.5, (9, 48))
        patches = torch.from_numpy(patches).cuda()
        mask = torch.tensor([1] * 9 + [0] * 3, device="cuda", dtype=torch.float32)
        actual = run("encoder", {"flattened_patches": patches, "source_mask": mask})
        with torch.inference_mode():
            embedding = model.encoder.embeddings(patches[None])
            hidden = model.encoder(
                flattened_patches=patches[None], attention_mask=mask[None]
            ).last_hidden_state
        for name, expected in [("patch_embeddings", embedding), ("encoder_hidden_state", hidden)]:
            torch.testing.assert_close(actual[name], expected[0], atol=5e-5, rtol=5e-5)
            print(seed, name, "matched", flush=True)
        state = {}
        for layer in range(2):
            cross = model.decoder.layer[layer].encoder_decoder_attention.attention
            for name, projection in [("k", "key"), ("v", "value")]:
                expected = getattr(cross, projection)(hidden)[0]
                torch.testing.assert_close(
                    actual[f"cross_{name}_{layer}"], expected, atol=5e-5, rtol=5e-5
                )
                state[f"cross_{name}_{layer}"] = actual[f"cross_{name}_{layer}"]
                state[f"past_{name}_{layer}"] = torch.zeros(12, 32, device="cuda")
        prefix = [0, 3, 7, 13, 17, 2, 5, 11]
        for position, token in enumerate(prefix):
            current = run(
                "decoder",
                {
                    **state,
                    "input_ids": torch.tensor([token], device="cuda", dtype=torch.int32),
                    "position": torch.tensor([position], device="cuda", dtype=torch.int32),
                    "source_mask": mask,
                },
            )
            with torch.inference_mode():
                expected = model.decoder(
                    input_ids=torch.tensor([prefix[: position + 1]], device="cuda"),
                    encoder_hidden_states=hidden,
                    encoder_attention_mask=mask[None],
                    use_cache=True,
                )
            torch.testing.assert_close(
                current["logits"][0], expected.logits[0, -1], atol=5e-5, rtol=5e-5
            )
            for layer in range(2):
                for name, attribute in [("k", "keys"), ("v", "values")]:
                    got = (
                        current[f"present_{name}_{layer}"][: position + 1]
                        .reshape(position + 1, 4, 8)
                        .permute(1, 0, 2)
                    )
                    reference = getattr(
                        expected.past_key_values.self_attention_cache.layers[layer], attribute
                    )[0]
                    torch.testing.assert_close(got, reference, atol=5e-5, rtol=5e-5)
                    state[f"past_{name}_{layer}"] = current[f"present_{name}_{layer}"]
            print(seed, "decoder", position, "matched", flush=True)
    print("All Pix2Struct encoder boundaries, cached logits, and KV states match.", flush=True)
