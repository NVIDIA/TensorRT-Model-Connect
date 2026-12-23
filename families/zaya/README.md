# Zaya Model Family

This family supports Zaya causal language models (`model_type: "zaya"`,
`ZayaForCausalLM`), such as `Zyphra/ZAYA1-8B`, through the `text_continuation`
Task API (`trtmc::internal::ITextContinuation`).

## Architecture Highlights

- Compressed Convolutional Attention (CCA) with causal depthwise and grouped
  1D convolutions over projected Q/K states, Q/K residual mixing, and a delayed
  recurrent value state.
- L2 Q/K normalization with learned per-KV-head key scaling and partial RoPE
  (`hybrid` full-causal and `hybrid_sliding` sliding-window layers).
- FP32 residual stream with learned per-channel residual scaling after attention
  and MoE blocks.
- Cross-layer EDA router MLP with balancing biases, an explicit skip expert
  class, and top-1 SwiGLU experts.
- Native C++ byte-fallback BPE tokenizer matching the checkpoint's
  `tokenizer.json` pipeline.

See `NOTICE` in this directory for checkpoint and reference attribution.

## FP8 quantization study (not shipped)

FP8 was measured for the routed experts and is not shipped: the engine is only
1.01x to 1.07x faster and the quality loss is not small. The family keeps
`quantization` at `none`.

Recipe (TensorRT 11.5.0.63, B200 and B300):

- Zyphra's `ZAYA1-8B-FP8-Experts` stores per-channel FP8 expert weights with
  dynamic per-token activations (compressed-tensors), which TensorRT cannot run
  as a static FP8 GEMM. Its layer list (experts only) was used as the recipe
  and the weights were quantized from the BF16 checkpoint at build time.
  `ZAYA1-8B-MXFP4-Experts` is MXFP4, not NVFP4; NVFP4 was not tried because
  FP8 does not ship.
- Quantized: the gate/up and down projections of all 16 experts in all 40
  layers (about 91 % of the weights), one weight scale per expert
  (`max(abs(w)) / 448`), static per-tensor activation scales calibrated on 512
  cnn_dailymail chat samples (up to 512 and 1024 tokens) with the FP32
  reference. The down inputs of layers 18, 19, 36, 37 and 38 are more than 20
  times the median and stay unquantized. Attention, router, embedding / tied
  output projection and norms stay unquantized.
- Graph: the selected expert is sliced from a constant of FP8 grid values,
  then `Quantize(1.0)` / `Dequantize(scale)`; the plan stores the experts as
  FP8 and runs FP8 GEMMs (225 FP8 layers in the plan). Everything else runs in
  fp32 as in the default build.

Speed (native runtime, `max_sequence_length` 2048, a prompt of about 25
tokens, 128 new tokens, greedy, best of 3 runs):

| GPU | Decode default / FP8 (ms per token) | Speed | Prompt default / FP8 (ms) | Bundle default / FP8 |
|---|---|---|---|---|
| B200 | 9.84 / 9.22 | 1.07x | 245 / 258 | 18.95 / 11.78 GiB |
| B300 | 9.35 / 9.25 | 1.01x | 243 / 251 | 18.95 / 11.78 GiB |

Decode runs one token per engine call and is bound by kernel launches (about
1700 layers per step), not by weight reads, so FP8 GEMMs give little.
For the default build, optimization level 3 gives no gain (within 1 % on
B200 and B300) and dynamic slices instead of the expert Gather give 1 % on
B200 and are 6 % slower on B300, so the default build is unchanged.

Quality against the FP32 reference (teacher-forced, 8 held-out
cnn_dailymail chat samples, 2681 steps, B200):

| Engine | KL mean / p99 | Top-1 vs FP32 |
|---|---|---|
| default (bf16 weights, fp32 math) | 0.00008 / 0.001 | 99.9 % |
| FP8 experts, all projections | 0.076 / 0.76 | 88.9 % |
| FP8 experts, outlier down projections unquantized | 0.071 / 0.72 | 88.8 % |
| FP8 gate/up only | 0.050 / 0.54 | 91.3 % |

- Greedy answers to 40 short factual and arithmetic questions (B200):
  default 40/40 correct, FP8 39/40 (`17 + 25` answered `32`); only 13 of 40 FP8 answers are
  identical to the default ones. On the premerge prompt the FP8 engine answers
  `Paris.` but does not stop there. On the four teacher-forced E2E texts the
  FP8 engine has top-1 95.8 % and KL 0.029 (B200 and B300).
- A PyTorch fake-quantization of the same recipe gives the same loss (KL
  0.074), so TensorRT runs the math faithfully and the loss comes from FP8
  itself: weights alone (W8A16) give KL 0.044, dynamic per-token activations
  0.081, per-channel weights with dynamic activations (the publisher recipe)
  0.077. Rounding the expert inputs to bf16 gives only 0.0008. Each block of
  five layers adds loss (layers 0 to 4: 0.027, layers 35 to 39: 0.003);
  quantizing only layers 25 to 39 still gives KL 0.016. Perplexity on the
  same text is unchanged (48.93 vs 48.94): the loss is spread as noise, but
  the expert routing flips on about 1.8 % of tokens per layer and greedy text
  changes.
- No NaN or Inf in any FP8 logit on B200 or B300.
