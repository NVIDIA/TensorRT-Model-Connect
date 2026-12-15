# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check both engine groups, local/global position rules, and cache eviction."""


def check_cached_decoder():
    import torch

    with torch.no_grad():
        _check_cached_decoder()


def _check_cached_decoder():
    import tensorrt as trt
    import torch
    from transformers import Exaone4Config, Exaone4ForCausalLM
    from transformers.models.exaone4.modeling_exaone4 import apply_rotary_pos_emb

    from families.exaone4 import model as owned

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(2053)
    config = Exaone4Config(
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        vocab_size=83,
        bos_token_id=1,
        eos_token_id=2,
        max_position_embeddings=32,
        sliding_window=3,
        layer_types=["sliding_attention"] * 3
        + ["full_attention"]
        + ["sliding_attention"] * 3
        + ["full_attention"],
        rope_theta=64.0,
        rope_scaling={
            "rope_type": "llama3",
            "factor": 4.0,
            "high_freq_factor": 4.0,
            "low_freq_factor": 1.0,
            "original_max_position_embeddings": 8,
        },
        attn_implementation="eager",
    )
    model = Exaone4ForCausalLM(config).eval()
    weights = {name: value.numpy() for name, value in model.state_dict().items()}
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    engines = {}
    for name, mode, first, last in [
        ("embedding", "embedding", 0, 0),
        ("block0", "block", 0, 4),
        ("block1", "block", 4, 8),
        ("head", "head", 0, 0),
    ]:
        engine = runtime.deserialize_cuda_engine(
            owned.compile_engine(config.to_dict(), weights, 16, mode, first, last)
        )
        assert engine is not None
        engines[name] = (engine, engine.create_execution_context())
    model.cuda()
    captured = {}
    for layer in range(8):

        def save(kind, index):
            def hook(module, inputs, output):
                captured[kind, index] = output.detach().clone()

            return hook

        model.model.layers[layer].register_forward_hook(save("hidden", layer))
        model.model.layers[layer].self_attn.k_norm.register_forward_hook(save("keys", layer))
        model.model.layers[layer].self_attn.v_proj.register_forward_hook(save("values", layer))

    def run(name, inputs):
        engine, context = engines[name]
        tensors = dict(inputs)
        for index in range(engine.num_io_tensors):
            key = engine.get_tensor_name(index)
            if engine.get_tensor_mode(key) == trt.TensorIOMode.OUTPUT:
                tensors[key] = torch.empty(tuple(engine.get_tensor_shape(key)), device="cuda")
        for key, tensor in tensors.items():
            assert context.set_tensor_address(key, tensor.data_ptr())
        assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        return {key: value for key, value in tensors.items() if key not in inputs}

    for sequence in [
        [1, 7, 11, 19, 31, 5, 13, 23],
        [1, 37, 41, 43, 47, 53, 59, 61],
        [1, 7, 11, 19, 31, 5, 13, 23],
    ]:
        cache = {
            f"past_{component}_{layer}": torch.zeros(16, 16, device="cuda")
            for layer in range(8)
            for component in ("k", "v")
        }
        for position, token in enumerate(sequence):
            ids = torch.tensor([sequence[: position + 1]], device="cuda")
            with torch.inference_mode():
                expected = model(ids, attention_mask=torch.ones_like(ids), use_cache=False)
            hidden = run(
                "embedding", {"input_ids": torch.tensor([token], device="cuda", dtype=torch.int32)}
            )["hidden"]
            for block in range(2):
                first, last = 4 * block, 4 * (block + 1)
                inputs = {
                    "hidden": hidden,
                    "position": torch.tensor([position], device="cuda", dtype=torch.int32),
                }
                inputs.update(
                    {
                        key: value
                        for key, value in cache.items()
                        if first <= int(key.rsplit("_", 1)[1]) < last
                    }
                )
                actual = run("block" + str(block), inputs)
                hidden = actual["next_hidden"]
                torch.testing.assert_close(
                    hidden[0], captured["hidden", last - 1][0, -1], atol=5e-5, rtol=5e-5
                )
                for layer in range(first, last):
                    keys = captured["keys", layer]
                    if config.layer_types[layer] == "sliding_attention":
                        cosine, sine = model.model.rotary_emb(
                            keys, torch.arange(position + 1, device="cuda")[None]
                        )
                        _, keys = apply_rotary_pos_emb(keys, keys, cosine, sine)
                    keys = keys[0].permute(1, 0, 2).reshape(position + 1, 16)
                    values = captured["values", layer][0]
                    for component, reference in [("k", keys), ("v", values)]:
                        present = actual[f"present_{component}_{layer}"]
                        torch.testing.assert_close(
                            present[: position + 1], reference, atol=5e-5, rtol=5e-5
                        )
                        cache[f"past_{component}_{layer}"] = present
            logits = run("head", {"hidden": hidden})["logits"][0]
            torch.testing.assert_close(logits, expected.logits[0, -1], atol=5e-5, rtol=5e-5)
            print("matched", position, token, flush=True)
    print("EXAONE block boundaries, all KV states, and logits match.", flush=True)
