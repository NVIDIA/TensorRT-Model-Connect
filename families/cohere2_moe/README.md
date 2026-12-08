# Cohere2 MoE

This family exposes BF16 greedy continuation for
[CohereLabs/North-Mini-Code-1.0](https://huggingface.co/CohereLabs/North-Mini-Code-1.0)
through the `text_continuation` Task. It uses one TensorRT engine on one CUDA GPU at batch size one.

A text prefix is encoded by the bundled ByteLevel BPE tokenizer, including the checkpoint's
beginning-of-sequence token. A token-ID prefix is consumed as supplied. Each request has a fresh
KV cache and its token budget includes both the prefix and the generated continuation. The
default budget is 2,048 tokens and the supported build range is 2 through 8,192, bounded by the
checkpoint configuration.

The decoder embeds BF16 weights. It computes RMS normalization, rotary phase, attention,
SwiGLU, expert routing and reduction, and logits in FP32. The static KV cache stores BF16
keys and values. The model applies interleaved rotary encoding and the attention window on
the layers that declare them.

The family test manifest pins the model revision. Stage that revision in the Hugging Face
cache, then run the declared testcase with the TensorRT backend and native binaries built.

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python -m pytest families/cohere2_moe/tests/test_e2e.py \
  --e2e-testcase north-mini-code-1.0-bf16-python-add
```

The independent full-prefix PyTorch reference follows the public
[Transformers Cohere2 MoE implementation](https://github.com/huggingface/transformers/blob/v5.14.0/src/transformers/models/cohere2_moe/modeling_cohere2_moe.py).
