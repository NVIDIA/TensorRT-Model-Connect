# LFM2 MoE

This family builds `LiquidAI/LFM2.5-24B-A2B` (`model_type` `lfm2_moe`) for
`text_continuation`: a hybrid decoder with 40 layers, 30 short-convolution
blocks and 10 grouped-query attention blocks, two dense SwiGLU layers and 38
routed MoE layers (64 experts, top-4 with sigmoid scores and an expert bias,
about 2B active of 24B parameters). The engine decodes one token per step with
a fixed state profile (`max_sequence_length` 2 to 1024, default 128); the
native runtime feeds the prompt token by token and decodes greedily with the
checkpoint's repetition penalty. Batch 1, one GPU.

## Precision

The default precision is `bf16`; `precision="fp32"` is still supported.

| Part | `bf16` (default) | `fp32` |
|---|---|---|
| Attention q/k/v/o, conv in/out, dense MLP, experts, embedding and `lm_head` | bf16 weights and GEMMs | fp32 |
| Router, norms, residual stream, attention softmax, conv taps | fp32 | fp32 |
| KV cache and conv state | fp32 | fp32 |

The checkpoint is bf16, so the bf16 weights are the original values. The four
selected experts are picked with one dynamic slice each (one device-to-host
copy of the expert ids per MoE layer). The native runtime keeps the KV cache
and conv state on the GPU between steps; only the logits row goes to the host.

Results: `max_sequence_length` 128 (the manifest config), TensorRT 11.4. Decode
is one engine step at position 64 plus the device state copies, median of 9
interleaved rounds. The native request is the `trtmc` runtime with the prompt
`The capital of France is` and 64 new tokens. Quality is teacher-forced over 6096 held-out tokens
(32 wikitext-2 test windows and 16 cnn_dailymail test chat samples of 128
tokens) against the PyTorch model: KL(reference || engine) per token and top-1
agreement.

| GPU | Decode before (fp32, Gather) | Decode fp32 | Decode bf16 | Native request before / after |
|---|---|---|---|---|
| B200 | 8.05 ms | 6.62 ms | 5.00 ms (1.61x) | 706 / 359 ms (1.97x) |
| B300 | 7.78 ms | 6.61 ms | 4.84 ms (1.61x) | 694 / 366 ms (1.90x) |

"Before" is the fp32 engine that picked the experts with one Gather per
projection and a runtime that copied the whole KV cache and conv state to the
host and back every step. That copy cost 1.9 ms per step at
`max_sequence_length` 128 and about 10 ms per step at 1024 (B200 and B300).
TensorRT 11.1 (B200): decode 8.14 -> 4.96 ms.

| Engine | KL vs PyTorch BF16 mean / p99 | Top-1 vs BF16 | KL vs PyTorch FP32 mean / p99 | Top-1 vs FP32 |
|---|---|---|---|---|
| fp32 | 0.081 / 0.98 | 87.8 % | 0.0045 / 0.056 | 99.2 % |
| bf16 (default) | 0.084 / 1.05 | 87.8 % | 0.054 / 0.77 | 90.3 % |

- PyTorch BF16 against PyTorch FP32 is already KL 0.081 with 87.7 % top-1:
  this model reacts strongly to any precision change. The bf16 engine is as
  close to PyTorch BF16 as the fp32 engine (0.084 vs 0.081).
- Plan size: 44.7 GiB (bf16), 89.3 GiB (fp32).
- NaN scan: no non-finite logit (held-out runs, 4 greedy prompts to the full
  profile, 128-token runs of random, the largest, one repeated and
  repeated-sentence token ids).
- E2E: `lfm2.5-24b-a2b-bf16` (premerge) is teacher-forced: the bundle's
  engine is fed the FP32 `transformers` greedy tokens of 7 prompts (64 tokens
  each, 448 steps) and must pick the FP32 token on at least 85 % of the steps
  with a mean KL(FP32 || engine) of at most 0.09 (measured 0.068 on B200 and
  0.059 on B300, TensorRT 11.5); the native runtime must pick the engine's
  token while its greedy text follows FP32. A free-running bf16 text may leave
  the FP32 text after one near tie, so it is not compared token by token.
  `lfm2.5-24b-a2b` (fp32, premerge) matches the FP32 `transformers` greedy
  tokens exactly.

## Quantization

`quantization="fp8"` quantizes the routed experts of the original BF16
checkpoint at build time. An FP8 build uses `precision="fp32"` for everything
else (the measured recipe); `--quantization fp8` without `--precision fp32`
stops with an error, because the default bf16 build is not quantized.

```python
BuildRequest(
    model_dir=...,
    output_path="lfm2.5-24b-a2b-fp8.bundle",
    family="lfm2_moe",
    task="text_continuation",
    precision="fp32",
    max_sequence_length=128,
    quantization="fp8",
)
```

Recipe (W8A8, static per-tensor scales):

- LiquidAI's `LFM2.5-24B-A2B-FP8` uses 128x128 block weight scales and dynamic
  per-group activations (compressed-tensors), which TensorRT cannot run as an
  FP8 GEMM, so the weights are quantized from the BF16 checkpoint instead.
- Quantized: the fused gate/up (`w1`, `w3`) and down (`w2`) projections of
  all experts of every MoE layer (about 95 % of the weights). One weight
  scale per layer and projection, `max(abs(w)) / 448`. Activation scales
  `amax / 448` were calibrated once with `calibrate_fp8_scales.py` (BF16 model
  in PyTorch, 512 cnn_dailymail chat samples of up to 512 and 1024 tokens,
  the largest expert input per layer) and are stored in
  `fp8_activation_scales.json`. The down inputs of layers 9, 21, 34 and 37
  are more than 20 times the median and stay fp32.
- Not quantized: attention, the conv blocks, the two dense MLP layers, the
  router, the embedding, `lm_head` and the norms. The official FP8 layer list
  (attention q/k/v/o, dense MLP and experts) and adding the conv in/out
  projections were measured: 1 % to 3 % faster decode, larger error (below).
- Graph: the four selected experts are picked with the same dynamic slices as
  in the unquantized engine, from a constant of FP8 grid values, then
  `Quantize(1.0)` and `Dequantize(scale)`; TensorRT stores the experts as FP8
  and runs the batched expert matmuls as FP8 GEMMs. Dequantize and matmul run
  in fp32.

Results against the default bf16 build: TensorRT 11.4, `max_sequence_length`
128, same setup as above (decode, a 5-token prompt plus 64 new tokens through
the engine, and the native request), one job per GPU.

| GPU | Decode bf16 / FP8 | Engine request bf16 / FP8 | Native request bf16 / FP8 |
|---|---|---|---|
| B200 | 5.12 / 4.94 ms (1.04x) | 353 / 340 ms (1.04x) | 360 / 359 ms (1.00x) |
| B300 | 5.13 / 4.90 ms (1.05x) | 354 / 338 ms (1.05x) | 353 / 351 ms (1.00x) |

| Engine | KL vs BF16 mean / p99 | Top-1 vs BF16 | KL vs FP32 | Perplexity |
|---|---|---|---|---|
| fp32 | 0.081 / 0.98 | 87.8 % | 0.0045 | 81.07 |
| bf16 (default) | 0.084 / 1.05 | 87.8 % | 0.054 | 80.15 |
| FP8 (experts) | 0.142 / 1.58 | 84.4 % | 0.136 | 81.84 |
| FP8, official layer list | 0.188 / 1.92 | 81.3 % | 0.191 | 81.6 to 81.7 |
| FP8, official list + conv in/out | 0.206 / 2.41 | 80.3 % | 0.205 | n/a |

PyTorch BF16 has perplexity 82.70 and PyTorch FP32 80.93 on the same text.
FP8 decodes as fast as the bf16 default and stores a smaller plan.

- Size: plan 44.7 GiB (bf16), 27.4 GiB (FP8), 89.3 GiB (fp32).
- NaN scan: no non-finite FP8 logit on B200 or B300 (same inputs as above).
- E2E (`lfm2.5-24b-a2b-fp8`, premerge): the same teacher-forced check as bf16
  with top-1 agreement of at least 80 % and a mean KL(FP32 || engine) of at
  most 0.14. Measured 0.880 / 0.095 on B200 and B300 (TensorRT 11.5);
  activation scales x0.3 give 0.824 / 0.224 and x0.1 give 0.667 / 0.731
  (both fail).
- Earlier measurements of the same recipe (before the bf16 default): at
  `max_sequence_length` 1024, KL vs BF16 0.098 to 0.099 (fp32 engine 0.063);
  TensorRT 11.1 (B200), KL vs BF16 0.139.

### NVFP4 (measured, not shipped)

NVFP4 W4A4 was built for the routed experts (block-16 e4m3 scales,
`weight_scale_2 = amax / (6 x 448)`, dynamic activation quantization with the
FP8 calibration amax / 6 as global scale). It does not meet the NVFP4 rules
(at least 0.8x FP8 speed on B200 and B300 and at most about 2x the FP8 loss):

| Layout | Decode vs FP8 (B200 / B300) | KL vs BF16 (x FP8) | Top-1 | Perplexity | Plan |
|---|---|---|---|---|---|
| W4A4, every expert in one batched GEMM, top-4 rows picked | 1.02x / 1.02x | 0.399 (2.8x) | 72.5 % | 82.75 | 15.8 GiB |
| W4A16, selected experts gathered and dequantized | 0.69x / 0.70x | 0.279 (2.0x) | 76.3 % | 84.4 | 17.2 GiB |

The W4A4 engine reads all 64 experts per token, which cancels the 4-bit
saving; picking FP4 experts before the GEMM is not possible (an FP4 constant
can only feed a Dequantize, and a static FP4 Quantize after a slice or gather
does not build). Its greedy text repeats words ("Paris. is is is ..."). With
the other projections FP8 as well (official list + conv) it is 1.06x faster
than that FP8 recipe on B300 at 2.0x its KL (0.412 vs 0.206), and 2.9x the KL
of the shipped FP8 build. Revisit with a TensorRT MoE path that runs block-scaled
FP4 GEMMs on the selected experts only.
