# ERNIE 4.5 MoE

This family builds `baidu/ERNIE-4.5-21B-A3B-Thinking` (`model_type`
`ernie4_5_moe`) for `text_continuation`: 28 decoder layers with grouped-query
attention (20 query heads, 4 KV heads), one dense SwiGLU layer (layer 0) and
27 MoE layers (64 routed experts, top-6 with softmax scores and a correction
bias, plus 2 shared experts), about 3B active of 21.8B parameters. The engine
decodes one token per step with a fixed KV profile (`max_sequence_length` 2 to
1024, default 128); the native runtime feeds the prompt token by token and
decodes greedily. Batch 1, one GPU.

## Precision

The default precision is `bf16`; `precision="fp32"` is still supported.

| Part | `bf16` (default) | `fp32` |
|---|---|---|
| Attention q/k/v/o, dense MLP, shared and routed experts, embedding and `lm_head` | bf16 weights and GEMMs | fp32 |
| Router and its correction bias, norms, residual stream, attention softmax | fp32 | fp32 |
| KV cache | fp32 | fp32 |

The checkpoint is bf16, so the bf16 weights are the original values. The six
selected experts are picked with one dynamic slice each from the expert stack
(both precisions).

Results: `max_sequence_length` 128 (the manifest config), TensorRT 11.5. Decode
is one engine step at position 64 plus the device KV copies, median of 9
interleaved rounds. The request is `The capital of France is` plus 64 greedy
tokens through the engine with a host argmax per token. Quality is
teacher-forced over 6096 held-out tokens (24 wikitext-2 test windows and 24 cnn_dailymail validation
articles of 128 tokens) against the PyTorch model: KL(reference || engine) per
token and top-1 agreement.

| GPU | Decode before (fp32, Gather) | Decode bf16, Gather | Decode bf16 (default) | Request before / after |
|---|---|---|---|---|
| B200 | 10.98 ms | 8.98 ms | 5.80 ms (1.89x) | 763 / 405 ms (1.88x) |
| B300 | 10.51 ms | 8.69 ms | 6.33 ms (1.66x) | 732 / 441 ms (1.66x) |

"Before" is the fp32 engine that picked the experts with one Gather per
projection. Picking the experts with slices instead of a Gather gives 1.4x to
1.55x by itself in bf16 (a Gather over the 64-expert stack was about half of
the fp32 decode step).

| Engine | KL vs PyTorch BF16 mean | Top-1 vs BF16 | KL vs PyTorch FP32 mean / p99 | Top-1 vs FP32 | Perplexity |
|---|---|---|---|---|---|
| fp32 | 0.0090 | 95.9 % | 0.0000 / 0.000 | 100 % | 43.99 |
| bf16 (default) | 0.0102 | 96.2 % | 0.0060 / 0.078 | 96.4 % | 43.96 |

- PyTorch BF16 against PyTorch FP32 is KL 0.0090 with 95.9 % top-1 (perplexity
  44.32 vs 43.99); the bf16 engine is as close to PyTorch FP32 as PyTorch BF16.
- fp16 weights and GEMMs were also measured: KL vs FP32 0.0036, decode 5.87 ms
  (B200) and 5.83 ms (B300); bf16 is kept because it holds the checkpoint
  values without a range risk.
- Plan size: 40.7 GiB (bf16), 81.3 GiB (fp32).
- fp32 also gains from the slices: decode 7.89 ms (B200) and 7.82 ms (B300),
  request 550 / 545 ms.
- NaN scan: no non-finite logit (held-out runs, 4 greedy prompts to the full
  profile, 128-token runs of random, the largest, one repeated and
  repeated-sentence token ids).
- E2E: `ernie4.5-21b-thinking-bf16` (premerge) is teacher-forced: the bundle's
  engine is fed the FP32 `transformers` greedy tokens of 7 prompts (48 tokens
  each, 336 steps) and must pick the FP32 token on at least 92 % of the steps
  with a mean KL(FP32 || engine) of at most 0.05 (measured 96.7 % / 0.019 on
  B200 and 96.7 % / 0.020 on B300, TensorRT 11.5); the native runtime must
  pick the engine's token while its greedy text follows FP32.
  `ernie4.5-21b-thinking` (fp32, premerge) matches the FP32 `transformers`
  greedy tokens exactly.


## Quantization

`quantization="fp8"` quantizes the routed experts of the original BF16
checkpoint at build time; everything else runs as in the selected precision
(bf16 by default, fp32 also works). The default stays unquantized.

```python
BuildRequest(
    model_dir=...,
    output_path="ernie4.5-21b-thinking-fp8.bundle",
    family="ernie4_5_moe",
    task="text_continuation",
    max_sequence_length=128,
    quantization="fp8",
)
```

Recipe (W8A8, static per-tensor scales):

- No FP8 checkpoint of ERNIE-4.5-21B-A3B-Thinking is published (no ModelOpt
  export; the only quantized safetensors export found is a third-party
  compressed-tensors NVFP4 weight-only pack), so the weights are quantized
  from the BF16 checkpoint.
- Quantized: the fused gate/up and the down projection of all 64 routed
  experts of every MoE layer (about 93 % of the weights). One weight scale per
  layer and projection, `max(abs(w)) / 448`. Activation scales `amax / 448`
  were calibrated once with `calibrate_fp8_scales.py` (BF16 model in PyTorch,
  512 cnn_dailymail chat samples of up to 512 and 1024 tokens, the largest
  expert input per layer) and are stored in
  `fp8_activation_scales.json`. The down input of layer 27 is more than 20
  times the median and stays bf16.
- Not quantized: attention, the shared experts, the dense MLP of layer 0, the
  router, the embedding, `lm_head` and the norms. Adding the shared experts
  and the dense MLP, then q/k/v, then the attention output projection was
  measured (below): up to 8 % more decode speed on B200 and none on B300,
  for 1.4x to 2x the error.
- Graph: the six selected experts are picked with the same dynamic slices as
  in the unquantized engine, from a constant of FP8 grid values, then
  `Quantize(1.0)` and `Dequantize(scale)`; TensorRT stores the experts as FP8
  and runs the expert matmuls as FP8 GEMMs (159 FP8 layers in the plan).
  Dequantize and matmul run in bf16.

Results against the default bf16 build: TensorRT 11.5, `max_sequence_length`
128, same setup as above, bf16 and FP8 in the same job.

| GPU | Decode bf16 / FP8 | Request bf16 / FP8 | Plan bf16 / FP8 |
|---|---|---|---|
| B200 | 6.07 / 5.44 ms (1.12x) | 424 / 380 ms (1.12x) | 40.7 / 21.9 GiB |
| B300 | 5.38 / 4.99 ms (1.08x) | 375 / 349 ms (1.07x) | 40.7 / 21.9 GiB |

Quality on 6096 held-out tokens (B200; B300 within 0.001 KL):

| Engine | KL vs FP32 mean / p99 | Top-1 vs FP32 | KL vs BF16 mean | Top-1 vs BF16 | Perplexity |
|---|---|---|---|---|---|
| fp32 | 0.0000 / 0.000 | 100 % | 0.0090 | 95.9 % | 43.99 |
| bf16 (default) | 0.0060 / 0.078 | 96.4 % | 0.0102 | 96.2 % | 43.96 |
| FP8 (experts) | 0.0427 / 0.477 | 91.3 % | 0.0441 | 90.9 % | 44.06 |

PyTorch BF16 has perplexity 44.32 and PyTorch FP32 43.99 on the same text.

- NaN scan: no non-finite FP8 logit on B200 or B300 (random, high and
  repeated ids; four greedy prompts).
- E2E (`ernie4.5-21b-thinking-fp8`, premerge): the same teacher-forced check
  as bf16, with top-1 agreement of at least 90 % and a mean KL(FP32 || engine)
  of at most 0.09. Measured 94.6 % / 0.048 on B200 and 95.2 % / 0.048 on B300.
  With the activation scales x0.3 it fails (90.8 % / 0.120 on B200, 91.1 % /
  0.110 on B300); with x0.1 it fails (78.6 % / 0.496 on B200, 79.2 % / 0.494
  on B300).

Layer lists measured (study harness, KL and top-1 against PyTorch FP32,
decode against the bf16 engine in the same job, B200 / B300):

| Quantized | Decode speedup | KL vs FP32 | Top-1 | Plan |
|---|---|---|---|---|
| experts (this recipe, layer 27 down bf16) | 1.07x / 1.20x | 0.041 / 0.042 | 91.5 % / 91.1 % | 21.9 GiB |
| experts, every layer | 1.10x / 1.13x | 0.042 / 0.042 | 91.4 % / 91.0 % | 21.7 GiB |
| experts, one weight scale per expert | 1.08x / 1.14x | 0.038 / 0.041 | 91.1 % / 90.8 % | 21.7 GiB |
| + shared experts and dense MLP | 1.15x / 1.10x | 0.059 / 0.060 | 89.7 % / 90.2 % | 21.0 GiB |
| + q/k/v | 1.15x / 1.12x | 0.075 / 0.075 | 88.2 % / 88.5 % | 20.8 GiB |
| + attention output projection | 1.15x / 1.18x | 0.085 / 0.086 | 87.8 % / 86.9 % | 20.6 GiB |
| experts, fp32 for everything else | 1.07x / 1.10x | 0.041 / 0.041 | 91.8 % / 91.8 % | 24.4 GiB |

The B300 study jobs ran on a slower bf16 baseline (6.3-6.6 ms) than the final
job (5.38 ms); the final table above is the reference.

### NVFP4 (measured, not shipped)

NVFP4 W4A4 was built for the routed experts (block-16 e4m3 scales,
`weight_scale_2 = amax / (6 x 448)`, dynamic activation quantization with the
FP8 calibration amax / 6 as global scale), every expert in one batched FP4
GEMM per projection and the six selected rows picked after it (an FP4
constant can only feed a Dequantize, so the experts cannot be sliced before
the GEMM). It decodes faster than FP8 (B200 4.39 vs 5.24 ms, 1.19x; plan
13.4 GiB) but its error is about 7x the FP8 error (KL vs FP32 0.292 vs 0.042,
top-1 79.7 % vs 91.4 %, perplexity 48.5 vs 44.2; B300 decode 4.29 vs 5.48 ms,
KL 0.290), far above the NVFP4 rule of
at most about 2x the FP8 loss.
