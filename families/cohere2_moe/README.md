# Cohere2 MoE

This family exposes BF16 greedy continuation for
[CohereLabs/North-Mini-Code-1.0](https://huggingface.co/CohereLabs/North-Mini-Code-1.0)
through the `text_continuation` Task. It uses one TensorRT engine on one CUDA GPU at batch size one.

A text prefix is encoded by the bundled ByteLevel BPE tokenizer, including the checkpoint's
beginning-of-sequence token. A token-ID prefix is consumed as supplied. Each request has a fresh
KV cache and its token budget includes both the prefix and the generated continuation. The
default budget is 2,048 tokens and the supported build range is 2 through 8,192, bounded by the
checkpoint configuration.

The decoder embeds BF16 weights. With `precision="bf16"`, the default, every matrix
multiplication (attention projections, attention scores and context, dense and expert
projections, router and logits) takes BF16 operands and gives an FP32 result. RMS
normalization, rotary phase, softmax, SwiGLU, expert routing and reduction, and the residual
stream stay FP32. `precision="fp32"` runs the matrix multiplications in FP32 as well. Both
precisions store BF16 keys and values in the static KV cache and have the same engine inputs
and outputs. The model applies interleaved rotary encoding and the attention window on the
layers that declare them.

The family test manifest pins the model revision. Stage that revision in the Hugging Face
cache, then run the declared testcase with the TensorRT backend and native binaries built.

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python -m pytest families/cohere2_moe/tests/test_e2e.py \
  --e2e-testcase north-mini-code-1.0-bf16-python-add
```

The BF16 case feeds the prompt and three other texts through the engine one token at a time
and bounds the teacher-forced KL divergence and top-1 agreement against the FP32 reference.
The `north-mini-code-1.0-fp32-python-add` case builds with `precision="fp32"` and requires the
exact reference tokens and text.

## Precision

`precision="bf16"` is the default. Measured with TensorRT 11.5 on the default 2,048-row cache:
the decode step drives the engine like the native runtime (plain enqueue, present rows copied
into the cache after every step, 128 steps at rows 512 to 639, median of 9 interleaved rounds).
Quality is teacher-forced on 40 held-out texts (code, chat and news, 10,240 scored tokens)
against the FP32 PyTorch reference in `tests/reference.py`; KL is KL(reference || engine) per
token.

| GPU | Precision | Decode step | Plan | KL mean | Top-1 | Non-finite |
|---|---|---|---|---|---|---|
| B200 | fp32 | 12.53 ms | 60.6 GiB | 0.0012 | 99.0% | 0 |
| B200 | bf16 | 5.80 ms (2.16x) | 57.8 GiB | 0.0023 | 98.0% | 0 |
| B300 | fp32 | 12.60 ms | 60.6 GiB | 0.0012 | 99.0% | 0 |
| B300 | bf16 | 5.63 ms (2.24x) | 56.8 GiB | 0.0023 | 98.0% | 0 |

The independent full-prefix PyTorch reference follows the public
[Transformers Cohere2 MoE implementation](https://github.com/huggingface/transformers/blob/v5.14.0/src/transformers/models/cohere2_moe/modeling_cohere2_moe.py).

## FP8 quantization study (not shipped)

FP8 was measured and is not offered: against the BF16 default it makes the decode step slower
on B200 and B300 (0.74x and 0.57x) and raises the KL against the FP32 reference about 3x. The
only gain is a smaller plan.

Recipe: the packed gate/up and down projections of the routed experts of layers 1 to 48 (95% of
the weights; the layer list of the publisher's
[North-Mini-Code-1.0-fp8](https://huggingface.co/CohereLabs/North-Mini-Code-1.0-fp8) checkpoint,
whose dynamic per-token activation scales TensorRT cannot run as a static FP8 GEMM), as
`Quantize -> Dequantize(fp32) -> MatMul` with one FP8 weight scale `amax / 448` per expert
(computed at build time) and one static input scale per layer and projection (`max(abs(input)) /
448` over 512 Nemotron post-training and cnn_dailymail samples). Three down projections whose
input scale was 29 to 38 times the median stayed BF16. Each selected expert was picked with one
dynamic slice from a constant of FP8 grid values (a Gather over the FP8 stack was slower); the
plan runs 93 FP8 GEMMs per decode step. The slice starts come from the router, so the FP8 step
cannot be captured in a CUDA graph.

TensorRT 11.5, default 2,048-row cache, 128 decode steps run like the native runtime (plain
enqueue, present rows copied into the cache), medians of 9 interleaved rounds; quality
teacher-forced on the 40 held-out texts of the precision table:

| Item | BF16 (default) | FP8 experts |
|---|---|---|
| Decode step, B200 | 5.76 ms | 7.81 ms (0.74x) |
| Decode step, B300 | 5.69 ms | 9.94 ms (0.57x) |
| Plan | 56.8 to 57.8 GiB | 30.4 GiB |
| KL mean / top-1 | 0.0023 / 98.0% | 0.0068 to 0.0069 / 96.4% to 96.7% |
| Non-finite values | 0 | 0 |

NVFP4 for the routed experts (block 16, weights only) was measured against the earlier FP32
default and was slower than FP8 with 3.5 times its KL (0.022, top-1 94.1%); it is not offered
either.
