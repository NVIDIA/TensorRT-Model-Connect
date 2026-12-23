# OLMoE

`families/olmoe` builds a one-token cached decoder for `allenai/OLMoE-1B-7B-0924`
(16 layers, 64 experts, 8 active per token) and runs greedy text generation in the
native runtime.

## Precision

| `--precision` | What runs in that precision |
|---|---|
| `bf16` (default) | the attention projections, the expert GEMMs, the embedding and `lm_head` (bf16 checkpoint weights, bf16 GEMMs) |
| `fp32` | everything |

In both precisions the residual stream, the norms, the router and its top-k, the
rotary embedding, the attention scores and softmax and the KV cache stay fp32, so
the engine inputs and outputs are the same. The 8 selected experts are picked with
one dynamic slice per expert from the constant expert stacks.

Measured on TensorRT 11.5.0.63, `max_sequence_length` 256 (the default), the
engine driven like the native runtime (KV cache copied on the device after each
step): decode = one step at position 128; request = `The capital of France is`
plus 64 greedy tokens with a host argmax per step; median of 9 interleaved rounds.

| GPU | Build | Plan | Decode | Request |
|---|---|---|---|---|
| B200 | fp32, Gather (before) | 25.8 GiB | 4.64 ms | 320 ms |
| B200 | fp32, slices | 25.8 GiB | 3.61 ms | 249 ms |
| B200 | bf16, Gather | 13.1 GiB | 3.95 ms | 272 ms |
| B200 | bf16, slices (default) | 13.1 GiB | 2.80 ms | 194 ms |
| B300 | fp32, Gather (before) | 25.8 GiB | 4.47 ms | 309 ms |
| B300 | fp32, slices | 25.8 GiB | 3.77 ms | 262 ms |
| B300 | bf16, Gather | 13.1 GiB | 3.83 ms | 266 ms |
| B300 | bf16, slices (default) | 13.1 GiB | 2.99 ms | 207 ms |

Quality, teacher-forced over 48 held-out windows of 128 tokens (24 WikiText-2
test, 24 `cnn_dailymail` validation; 6096 predictions), against PyTorch FP32:

| Model | KL mean / p99 | Top-1 | Perplexity |
|---|---|---|---|
| PyTorch BF16 | 0.0014 / 0.014 | 98.2 % | 13.594 |
| fp32 engine | 0.0000 / 0.0000 | 100 % | 13.589 |
| bf16 engine (default) | 0.0007 / 0.008 | 98.2 % | 13.590 |

No non-finite logits in a scan of the held-out windows, four greedy prompts to the
full cache and four 256-token stress inputs (random ids, the largest ids, one
repeated token, a repeated sentence).

The premerge E2E case `olmoe-1b-7b-bf16-teacher-forced` feeds the FP32
`transformers` greedy tokens of 7 prompts (64 tokens each) through the bf16
engine and requires top-1 agreement >= 0.95 and mean KL(FP32 || engine) <= 0.003
(measured 0.993 / 0.0002 on B200); `olmoe-1b-7b-greedy` keeps the exact-token
check of the fp32 build.

## Quantization

`quantization="fp8"` (with the default `precision="bf16"`) runs the routed experts
as FP8 GEMMs. No ModelOpt FP8 checkpoint of OLMoE exists, so the experts of the
original BF16 checkpoint are quantized while the engine is built; FP8 weights are
never stored.

```python
BuildRequest(
    model_dir=...,
    output_path="olmoe-1b-7b-fp8.bundle",
    family="olmoe",
    task="text_generation",
    precision="bf16",
    quantization="fp8",
)
```

Recipe (W8A8, static per-tensor scales, see `quantization.py`):

- Quantized: the gate/up and down projections of all 64 experts in all 16
  layers (about 93 % of the weights). One weight scale per layer and projection,
  `max(abs(w)) / 448`. One input scale per layer and projection, `amax / 448`,
  the largest input any expert saw; calibrated once with `calibrate_fp8_scales.py`
  (BF16 model in PyTorch, the first 512 `cnn_dailymail` 3.0.0 train articles at
  up to 512 tokens, every expert received tokens) and stored in
  `fp8_activation_scales.json`. No input is above 20 times the median of its kind.
- Not quantized: q/k/v/o, the router, the embedding, `lm_head`, the norms and the
  attention core.
- Graph: the 8 selected experts are sliced from a constant of FP8 grid values,
  then `Quantize(1.0)` and `Dequantize(scale)` to bf16; TensorRT stores the
  experts as FP8 (the plan holds the `[64, 2048, 2048]` and `[64, 1024, 2048]`
  stacks as FP8 and the slices copy FP8 bytes) and the expert GEMMs take FP8
  activations and FP8 weights.

Results against the default bf16 build, TensorRT 11.5.0.63, same setup as above
(decode at position 128 of 256, request = prompt + 64 tokens, interleaved rounds
in one job per GPU):

| GPU | Plan bf16 / FP8 | Decode bf16 / FP8 | Request bf16 / FP8 |
|---|---|---|---|
| B200 | 13.1 / 7.1 GiB | 2.88 / 2.58 ms (1.11x) | 199 / 179 ms (1.11x) |
| B300 | 13.1 / 7.1 GiB | 3.08 / 2.76 ms (1.11x) | 213 / 191 ms (1.11x) |

| Engine | KL vs PyTorch FP32 mean / p99 | Top-1 vs FP32 | Perplexity |
|---|---|---|---|
| bf16 (default) | 0.0007 / 0.008 | 98.2 % | 13.590 |
| FP8 experts | 0.0059 / 0.047 | 95.7 % | 13.650 |

Same numbers on B200 and B300. No non-finite logits in the scan above.

Measured and not used (B200, same harness, decode against the bf16 build):

| Variant | Decode | KL vs FP32 | Why not |
|---|---|---|---|
| FP8 experts with a weight scale per expert (applied after the GEMM) | 1.12x | 0.0062 | no better than one scale per layer |
| + FP8 q/k/v | 1.12x | 0.0081 | 1 % faster for 35 % more error |
| + FP8 q/k/v/o | 1.16x | 0.0091 | 4 % faster for 55 % more error |
| NVFP4 experts, all 64 experts as one batched FP4 GEMM | 1.47x (1.32x of FP8) | 0.060 | 10x the FP8 error (limit about 2x); an FP4 constant can only feed a Dequantize, so the 8 selected experts cannot be picked before the GEMM |

The premerge E2E case `olmoe-1b-7b-fp8-teacher-forced` uses the same
teacher-forced check as the bf16 case with top-1 >= 0.95 and mean KL <= 0.006
(measured 0.982 / 0.0033 on B200 and 0.989 / 0.0030 on B300).
