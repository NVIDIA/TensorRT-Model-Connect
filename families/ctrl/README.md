# Salesforce CTRL

The `ctrl` family runs [Salesforce/ctrl](https://huggingface.co/Salesforce/ctrl)
through the native `text_continuation` task on one TensorRT GPU, in fp16 by
default.
The checkpoint uses control codes at the start of the prompt. For example,
`Wikipedia The llama is` asks for a continuation in the Wikipedia domain.

The builder reads the published PyTorch state dictionary with the
weight-only loader, validates tensor names and shapes, and builds one
strongly typed engine with separate prefill and one-token decode profiles.
The runtime handles the checkpoint's case-sensitive character BPE and the
fixed-capacity KV cache. Requests can provide UTF-8 text or token IDs.
The default cache capacity is 256 tokens. Set `--max-sequence-length`
when building a bundle for a different request length. Text requests are
limited to 1 MiB before tokenization.

The premerge tests compare native greedy token IDs and decoded text with
the pinned Transformers reference. They exercise text tokenization, direct
token IDs, and decode through the last cache row. The FP32 cases require the
exact FP32 Transformers tokens; the fp16 cases require every generated token to
be at most 1.0 logit below the FP32 model's top logit for the same prefix.

## Precision

The default build is fp16 (`--precision fp16`); `bf16` and `fp32` are also
accepted. The weights, the projections, the ReLU feed-forward and the
language-head product run in the build precision. The residual stream, the
layer norms, the attention, the KV cache and the logits stay float32, so the
engine inputs and outputs and the runtime are the same for every precision.

TensorRT 11.5, 256-row cache, one decode step at 128 cached rows and one
128-token prefill:

| Build | Decode B200 | Decode B300 | Prefill B200 | Prefill B300 | Plan (B200 / B300) |
|---|---|---|---|---|---|
| fp32 | 3.43 ms | 3.29 ms | 13.18 ms | 12.69 ms | 6,260 MiB |
| fp16 | 2.68 ms (1.28x) | 2.39 ms (1.37x) | 3.43 ms (3.8x) | 3.12 ms (4.1x) | 3,137 / 3,739 MiB |

Against the FP32 Transformers model on 4,096 next-token positions of
WikiText-2 test text (16 windows of 256 tokens, each starting with the
`Wikipedia` control code), fp16 has KL 1.7e-5 (B200) and 7.0e-6 (B300),
top-1 agreement 99.7% / 99.8% and perplexity 24.601 / 24.600 against 24.600;
no output is non-finite. bf16 is about as fast (2.50 / 2.37 ms) but less exact
(KL 3.1e-4, top-1 98.3%).

## FP8 quantization

`--precision fp16 --quantization fp8` quantizes the original checkpoint while
the engine is built; no FP8 weights are stored. Recipe (dense-LLM guideline,
ModelOpt and Edge-LLM public recipes): all six projections of the 48 blocks
(`Wq`, `Wk`, `Wv`, the attention output `dense`, `ffn.0` and `ffn.2`) are
W8A8 with FP8 e4m3 weights (one scale per tensor, `amax / 448`, floor 2^-24)
and static per-tensor input scales (ModelOpt `FP8_DEFAULT_CFG` max calibration
over 256 windows of 256 tokens of WikiText-2 training text, each starting with
the `Wikipedia` control code, `calibrate_fp8_scales.py`, stored in
`fp8_activation_scales.json`; no projection is an outlier). The token
embedding and tied language head, the layer norms, the float32 attention and
KV cache are not quantized. The Dequantize layers and the GEMMs use fp16:
the largest calibrated projection output is about 2.5e3, and float32
Dequantize layers were 3% to 5% slower per decode step at the same accuracy.

TensorRT 11.5, 256-row cache, one decode step at 128 cached rows and one
128-token prefill:

| Build | Decode B200 | Decode B300 | Prefill B200 | Prefill B300 | Plan (B200 / B300) |
|---|---|---|---|---|---|
| fp16 | 2.61 ms | 2.39 ms | 3.66 ms | 3.10 ms | 3,137 / 3,739 MiB |
| FP8 | 2.36 ms (1.11x) | 2.21 ms (1.08x) | 3.04 ms (1.21x) | 2.75 ms (1.13x) | 1,891 / 2,494 MiB |

A decode step is bound by the number of kernels (about 1,450 plan layers for
48 blocks), not by the weight bytes, so FP8 gains less at decode than the
weight size suggests. On the same 4,096 WikiText-2 test positions FP8 has KL
0.0053 (B200) and 0.0054 (B300) against the FP32 Transformers model, top-1
agreement 95.2% / 95.1% and perplexity 24.657 / 24.652 against 24.600; no
output is non-finite. The FP8 E2E cases bound every generated token at 1.5
logits below the FP32 model's top logit; they measure 0 on B200 and B300
(every token equals the FP32 greedy token), and builds with the activation
scales multiplied by 0.1 or 0.3 fail them.
