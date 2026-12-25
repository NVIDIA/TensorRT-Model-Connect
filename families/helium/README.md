# Helium

This family builds the [Helium-1 Preview 2B](https://huggingface.co/kyutai/helium-1-preview-2b) checkpoint for the `text_continuation` task on TensorRT. It supports BF16, one GPU, batch size one, and a fixed KV cache of up to 4,096 tokens.

Use raw text or token IDs as a prefix and set `max_new_tokens` for greedy continuation. The model is a multilingual base decoder. Text inputs use the checkpoint's Unigram tokenizer and BOS template. Token-ID inputs are used as supplied. Output ends at EOS or the token limit.

The checkpoint is licensed under CC BY 4.0 and is obtained separately.

## Precision

The build is BF16. The decoder projections (query, key, value, attention output, gate, up and
down) are BF16 GEMMs on the checkpoint's BF16 weights, with FP32 accumulation in the kernel and
one BF16 rounding of each result. The language head, the norms, the SwiGLU product, the
attention scores and the softmax run in FP32; the KV cache is BF16 and the logits are FP32.

TensorRT 11.5, 4,096-row cache, one decode step after 128, 1,024 and 3,000 cached tokens, one
64-token prefill chunk and one request of 100 prompt tokens and 64 new tokens, against the
earlier build with FP32 projection GEMMs at optimization level 1:

| GPU | Build | Decode 128 | Decode 1,024 | Decode 3,000 | Prefill 64 | Request | Plan |
|---|---|---|---|---|---|---|---|
| B200 | FP32 GEMMs | 2.69 ms | 3.84 ms | 6.96 ms | 6.45 ms | 200 ms | 6,868 MiB |
| B200 | BF16 GEMMs | 2.16 ms (1.25x) | 3.34 ms (1.15x) | 6.47 ms (1.08x) | 2.46 ms (2.6x) | 158 ms (1.27x) | 4,395 MiB |
| B300 | FP32 GEMMs | 2.65 ms | 3.79 ms | 6.86 ms | 6.03 ms | 207 ms | 6,868 MiB |
| B300 | BF16 GEMMs | 1.94 ms (1.37x) | 3.10 ms (1.22x) | 6.15 ms (1.12x) | 2.18 ms (2.8x) | 152 ms (1.36x) | 4,393 MiB |

Teacher forced over 12,288 next-token positions (24 WikiText-2 test and 24 CNN/DailyMail
validation windows of 256 tokens) against the Transformers FP32 model, the BF16-GEMM engine
has KL 1.2e-4, top-1 agreement 99.4% to 99.5% and perplexity 9.808 to 9.809 (FP32 9.807;
FP32-GEMM engine KL 1.0e-4, top-1 99.5%; Transformers BF16 KL 2.8e-4, top-1 98.7%). No logit is
non-finite.

## FP8

`quantization="fp8"` quantizes the original BF16 checkpoint while the engine is built (no FP8
checkpoint of Helium-1 Preview exists). The query, key, value, attention output, gate, up and
down projections of every decoder layer run as FP8 GEMMs: per-tensor weight scale
`max(abs(weight)) / 448` and a static per-tensor input scale from ModelOpt `FP8_DEFAULT_CFG`
max calibration, stored in `fp8_activation_scales.json`. The Dequantize layers and the GEMM
output are BF16. An input scale more than 20 times the median of its kind stays BF16: the `down`
projections of layers 1 and 23 (over 50 times). The embedding, the language head, the norms and the
attention stay as in the BF16 build. Other model configs need a new table from
`calibrate_fp8_scales.py`; the build refuses them until then.

TensorRT 11.5, same measurements as above:

| GPU | Build | Decode 128 | Decode 1,024 | Decode 3,000 | Prefill 64 | Request | Plan |
|---|---|---|---|---|---|---|---|
| B200 | BF16 | 2.15 ms | 3.31 ms | 6.40 ms | 2.46 ms | 157 ms | 4,395 MiB |
| B200 | FP8 | 1.75 ms (1.22x) | 2.89 ms (1.14x) | 6.01 ms (1.06x) | 2.01 ms (1.23x) | 136 ms (1.16x) | 2,596 MiB |
| B300 | BF16 | 1.93 ms | 3.08 ms | 6.10 ms | 2.23 ms | 151 ms | 4,393 MiB |
| B300 | FP8 | 1.60 ms (1.21x) | 2.71 ms (1.14x) | 5.76 ms (1.06x) | 1.87 ms (1.19x) | 137 ms (1.10x) | 2,596 MiB |

Over the same 12,288 positions against the Transformers FP32 model, the FP8 engine has KL
0.0076 to 0.0077, top-1 agreement 96.0% to 96.2% and perplexity 9.818 to 9.821 (FP32 9.807).
No logit is non-finite.
