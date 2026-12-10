# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise native cache growth and reuse against the pinned Transformers implementation."""

import json
import os
import subprocess
from pathlib import Path

import pytest

from .test_tokenizer import _tokenizer


@pytest.mark.gpu
@pytest.mark.trt
def test_native_cache_growth_and_request_reset(tmp_path: Path):
    import numpy as np
    import torch
    from tokenizers import Tokenizer
    from transformers import ZambaConfig, ZambaForCausalLM

    from tensorrt_model_connect import BuildRequest, build

    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    native = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"]) / "test_zamba_sdk_cpp"
    tokenizer_json = json.dumps(_tokenizer())
    tokenizer = Tokenizer.from_str(tokenizer_json)
    vocab = tokenizer.get_vocab_size()
    config = ZambaConfig(
        vocab_size=vocab,
        hidden_size=16,
        intermediate_size=32,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_hidden_layers=4,
        attn_layer_offset=0,
        mamba_expand=2,
        mamba_d_state=4,
        mamba_d_conv=4,
        mamba_dt_rank=4,
        n_mamba_heads=2,
        max_position_embeddings=272,
        use_mamba_kernels=False,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    config._attn_implementation = "eager"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(524)
        checkpoint_model = ZambaForCausalLM(config).eval().to(dtype=torch.bfloat16)
    checkpoint = tmp_path / "checkpoint"
    checkpoint_model.save_pretrained(checkpoint)
    (checkpoint / "tokenizer.json").write_text(tokenizer_json, encoding="utf-8")
    bundle = tmp_path / "zamba.bundle"
    build(
        BuildRequest(
            model_dir=checkpoint,
            output_path=bundle,
            family="zamba",
            task="text_continuation",
            precision="bf16",
            max_sequence_length=272,
        )
    )

    rng = np.random.default_rng(524)
    prefix_long = rng.integers(3, vocab, 255, dtype=np.int32)
    prefix_short = rng.integers(3, vocab, 30, dtype=np.int32)
    max_new = 6

    def generate(model, prefix):
        tokens = torch.tensor(prefix, device="cuda", dtype=torch.long).unsqueeze(0)
        return model.generate(
            input_ids=tokens,
            max_new_tokens=max_new,
            do_sample=False,
            use_cache=False,
            attention_mask=torch.ones_like(tokens),
            output_scores=True,
            return_dict_in_generate=True,
        )

    prev_precision = torch.get_float32_matmul_precision()
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    expected = []
    try:
        reference = checkpoint_model.to(device="cuda")
        with torch.inference_mode():
            prefixes = (prefix_long, prefix_short)
            narrow = [generate(reference, prefix) for prefix in prefixes]
            reference.float()
            for prefix, bf16 in zip(prefixes, narrow, strict=True):
                fp32 = generate(reference, prefix)
                expected.append(fp32.sequences[0, len(prefix) :].tolist())
                assert len(fp32.scores) == max_new
                assert torch.equal(bf16.sequences, fp32.sequences)
                # For each of six steps per prefix, both candidate scores may
                # move by the maximum observed BF16-vs-FP32 logit difference.
                for narrow_logits, wide_logits in zip(bf16.scores, fp32.scores, strict=True):
                    bound = (narrow_logits - wide_logits).abs().max().item()
                    top_two = wide_logits.topk(2).values[0]
                    margin = (top_two[0] - top_two[1]).item()
                    assert margin > 2 * bound, (margin, bound)
    finally:
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
        torch.set_float32_matmul_precision(prev_precision)

    long_file, short_file = tmp_path / "long.bin", tmp_path / "short.bin"
    prefix_long.tofile(long_file)
    prefix_short.tofile(short_file)
    common = [str(native), str(bundle), str(runtime)]
    count = f"max_new_tokens={max_new}"
    # The 255-token request grows beyond the optimization point. The short
    # request begins with stale cache storage and grows beyond the 32-row bucket.
    fresh_output = subprocess.check_output(
        [*common, "tokens", str(short_file), count], text=True, timeout=120
    )
    reused_output = subprocess.check_output(
        [*common, "tokens-after", str(short_file), str(long_file), count], text=True, timeout=120
    )
    fresh = json.loads(fresh_output.strip().split("\n")[-1])
    primer, reused = [json.loads(line) for line in reused_output.strip().split("\n")]
    assert all(len(ids) == max_new for ids in expected)
    assert [primer["token_ids"], reused["token_ids"]] == expected
    assert reused["token_ids"] == fresh["token_ids"]
    assert reused["text"] == fresh["text"]
    expected_text = [tokenizer.decode(ids, skip_special_tokens=True) for ids in expected]
    assert [primer["text"], reused["text"]] == expected_text
