# Youtu-LLM-2B text generation

The supported checkpoint is `tencent/Youtu-LLM-2B` at revision
`d69af0fc88814aafe7528eda55b63283c7790931`. The native profile runs
single-request greedy generation of raw prompts (no chat template) with an
fp16 (default) or FP32 TensorRT decoder that takes one token per step.

```sh
trtmc build Youtu-LLM-2B -o youtu-llm-2b.bundle --family youtu \
  --task text_generation --precision fp16 --max-sequence-length 128
trtmc run youtu-llm-2b.bundle --prompt "The capital of France is" --max-new-tokens 16
```

## Precision

`--precision fp16` (the default) stores the projection, embedding and LM head
weights and the KV cache in fp16 and runs the projections and attention
products in fp16. The residual stream, the RMS norms, rotary positions, the
attention scores and softmax, and the logits stay FP32. `--precision fp32`
builds the FP32 decoder (TF32 off), which matches FP32 Transformers.

TensorRT 11.5.0.63, default 256-token cache. Step: one runtime decoder step
(engine, logits to host, cache copy), positions 0 to 127. Quality: 40
WikiText-2 test passages of 128 tokens, fed one token per step without a BOS
token (as the runtime feeds raw prompts), against FP32 Transformers.

| GPU | Build | Plan | Step | Mean KL | Top-1 agreement | Perplexity |
|---|---|---|---|---|---|---|
| B200 | FP32 | 7.3 GiB | 3.44 ms | 0 | 100% | 262.97 |
| B200 | fp16 | 3.7 GiB | 2.59 ms (1.33x) | 2e-4 | 99.3% | 263.2 |
| B300 | FP32 | 7.3 GiB | 3.31 ms | 0 | 100% | 262.97 |
| B300 | fp16 | 4.1 GiB | 2.56 ms (1.30x) | 5e-4 | 98.8% | 263.1 |

FP32 Transformers perplexity on the same passages is 262.97. Transformers in
bf16 gives KL 0.006 on the same passages, fp16 1e-4. The largest projection
input of the FP32 model is about 1,400 (the down projection of layer 8), well
inside the fp16 range. No output was non-finite. The fp16 premerge case
matches the FP32 Transformers greedy tokens exactly.

## FP8 quantization study (not shipped)

FP8 is not offered: it loses too much accuracy on this model, and the decode
step gains little. No FP8 or NVFP4 checkpoint of Youtu-LLM-2B exists, so the
study quantized the original checkpoint at build time (code not committed):

- In all 32 layers: `q_a_proj` and `kv_a_proj_with_mqa` (one shared input
  scale), `q_b_proj`, `kv_b_proj`, `o_proj`, `gate_proj` and `up_proj` (one
  shared input scale) and `down_proj` as FP8 (e4m3) GEMMs. Embeddings, norms,
  attention products and the LM head stayed as in fp16.
- Weights: one per-tensor scale per projection, `max(abs(weight)) / 448`.
  Inputs: one static per-tensor scale per projection input,
  `max(abs(input)) / 448`, calibrated during the build by an fp16 engine that
  outputs the largest input of every projection while it runs 32 paragraphs
  of English, Chinese, code and dialogue written for the study.

TensorRT 11.5.0.63, same step and passages as in "Precision" (the fp16 rows
come from the same jobs as the FP8 rows):

| GPU | Build | Plan | Step | Mean KL | Top-1 agreement | Perplexity |
|---|---|---|---|---|---|---|
| B200 | fp16 (default) | 3.7 GiB | 2.60 ms | 2e-4 | 99.3% | 263.2 |
| B200 | FP8, fp32 Dequantize | 2.1 GiB | 2.61 ms (1.00x) | 0.19 | 80.8% | 299.1 |
| B200 | FP8, fp16 Dequantize | 2.1 GiB | 2.45 ms (1.06x) | non-finite | - | - |
| B300 | fp16 (default) | 4.1 GiB | 2.57 ms | 5e-4 | 99.1% | 263.3 |
| B300 | FP8, fp32 Dequantize | 2.6 GiB | 2.34 ms (1.10x) | 0.22 | 79.5% | 313.6 |
| B300 | FP8, fp16 Dequantize | 2.6 GiB | 2.24 ms (1.15x) | non-finite | - | - |

- No subset is close to fp16 (B200, fp32 Dequantize): attention projections
  only KL 0.135, MLP only 0.086, `gate_proj`/`up_proj` only 0.058.
- The loss comes from the model, not from TensorRT: the same quantization
  simulated in PyTorch on the FP32 model gives KL 0.19 to 0.20. FP8 weights
  alone give 0.08 (per-channel scales: 0.073, so weight-only FP8 does not
  help either), static FP8 inputs alone 0.15 to 0.18, and per-token dynamic
  input scales 0.08. The passages have no BOS token, as the runtime feeds raw
  prompts; with a BOS token in front the simulated loss is 0.033, still 25x
  that of Transformers in bf16 (0.0013).
- With fp16 Dequantize the FP8 engine output is non-finite on both GPUs,
  also with only the attention projections quantized, although no projection
  output of the FP32 model exceeds about 700.
- The step runs about 800 TensorRT layers per token; GEMM layers take about
  half of the profiled time on B300, so smaller weights give at most 1.15x.

NVFP4 was not measured, since FP8 already fails on accuracy.
