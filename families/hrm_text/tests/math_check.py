# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare recurrent hidden states and logits under bidirectional and causal masks."""


def check_math(precision="fp32"):
    import numpy as np
    import tensorrt as trt
    import torch
    from transformers import HrmTextConfig, HrmTextForCausalLM
    from families.hrm_text.model import compile_engine

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(2044)
    config = HrmTextConfig(hidden_size=16, intermediate_size=24, num_attention_heads=2, head_dim=8,
        num_hidden_layers=1, H_cycles=2, L_cycles=2, vocab_size=32, max_position_embeddings=16,
        embedding_scale=3.5, bos_token_id=6, eos_token_id=11, pad_token_id=5, attn_implementation="eager")
    reference = HrmTextForCausalLM(config).eval()
    with torch.no_grad():
        reference.model.z_L_init.copy_(torch.linspace(-0.02, 0.03, 16))
    weights = {name: value.numpy() for name, value in reference.state_dict().items()}
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    engine = runtime.deserialize_cuda_engine(compile_engine(config.to_dict(), weights, 8, precision=precision))
    # fp16 rounds the projections and the attention; the FP32 build must match the reference closely.
    tolerance = 5e-5 if precision == "fp32" else 1e-2
    assert engine is not None
    context = engine.create_execution_context()
    reference.cuda()
    observed = []
    for sequence, prefix in (([6, 3, 7, 8], 4), ([6, 3, 7, 8, 9, 10], 4),
                             ([6, 3, 7, 8, 9, 10], 1), ([6, 3, 7, 8], 4)):
        length = len(sequence)
        ids = torch.tensor(sequence + [5] * (8 - length), dtype=torch.int32, device="cuda")
        mask = np.full((1, 8, 8), -1e9, dtype=np.float32)
        for query in range(8):
            for key in range(length):
                if (query < prefix and key < prefix) or key <= query:
                    mask[0, query, key] = 0
        inputs = {"input_ids": ids, "attention_mask": torch.from_numpy(mask).cuda(),
                  "last_position": torch.tensor([length - 1], dtype=torch.int32, device="cuda")}
        outputs = {"hidden_states": torch.empty(8, 16, device="cuda"), "logits": torch.empty(1, 32, device="cuda")}
        for name, tensor in {**inputs, **outputs}.items():
            assert context.set_tensor_address(name, tensor.data_ptr())
        assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        with torch.inference_mode():
            expected = reference.model(input_ids=ids[:length].long()[None], attention_mask=torch.ones(1, length, device="cuda"),
                token_type_ids=torch.tensor([[1] * prefix + [0] * (length - prefix)], device="cuda"), use_cache=False).last_hidden_state
            logits = reference.lm_head(expected[:, -1])
        torch.testing.assert_close(outputs["hidden_states"][:length], expected[0], atol=tolerance, rtol=tolerance)
        torch.testing.assert_close(outputs["logits"], logits, atol=tolerance, rtol=tolerance)
        observed.append(outputs["logits"].clone())
    assert not torch.equal(observed[1], observed[2]), "prefix visibility must change the recurrent result"
    torch.testing.assert_close(observed[0], observed[3], atol=0, rtol=0)
