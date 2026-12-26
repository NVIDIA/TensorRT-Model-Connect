# Language Perceiver

This family implements `deepmind/language-perceiver` at revision
`47a1ba43d8198ea10cf9a158fce114953e9441a1` as
`masked_text_to_token_scores` on one GPU, in fp16 by default (see
[Precision](#precision)). Supply pretokenized
Perceiver byte IDs: the vocabulary has 262 entries, bytes use IDs 6–261,
and `[MASK]` is ID 3. All supplied positions, including ID 0, participate
in attention. Raw text tokenization is outside this runtime path.

The graph embeds input IDs and positions, cross-attends 256 learned latents
to the inputs, applies all 26 latent self-attention layers, and decodes
learned position queries against the latents. Decoder queries are independent,
so only requested masked positions are evaluated. The tied input embedding
table projects decoder features to vocabulary logits. LayerNorm uses the
reference modules' epsilon of `1e-5`.

The native Task returns dense logits for masked positions with original
token indices and vocabulary identity `deepmind/language-perceiver`.
The default sequence profile is 1–64 tokens; builders may request up to
the 2048 learned input positions. The manifest qualifies lengths 1, 5, 13,
32, and 64, multiple masks, ID 0, and repeated invocation against the full
independent Transformers FP32 decoder: the fp32 case `language-perceiver` at
`atol=0.001`, `rtol=0.0001`, the fp16 case `language-perceiver-fp16` at
`atol=0.3` plus the same top-1 byte wherever the reference's top-1 margin is
wider than `0.6`.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/perceiver/tests --e2e-model perceiver -q
```

Set `TRTMC_PERCEIVER_MODEL_DIR` to the pinned checkpoint directory,
`TRTMC_BINARY` to `trtmc`, and `TRTMC_RUNTIME_ROOT` to the directory containing
the backend and `libtrtmc_model_perceiver.so`. The test uses locally cached
checkpoint files when the model directory is omitted.

## Precision

The default precision is fp16: embeddings, projections, attention, GELU and
the vocabulary projection run in fp16, and every LayerNorm computes its
statistics in fp32. The engine still reads int32 IDs and writes fp32 logits,
so the runtime and the bundle format are the same for both precisions.
`--precision fp32` builds the float32 graph with TF32 off.

The 256 latents set the work of every request, so the time does not depend on
the number of input tokens (1 to 64). Engine call as the runtime makes it
(enqueue to completion, no CUDA graph), TensorRT 11.5, both precisions in one
job per GPU:

| GPU | fp32 | fp16 | Speedup | Plan |
|---|---|---|---|---|
| B200 | 4.36 ms | 1.24 ms | 3.5x | 769 -> 388 MiB |
| B300 | 4.13 ms | 1.29 ms | 3.2x | 770 -> 391 MiB |

Quality against Transformers FP32 on 800 windows of the wikitext-103 test
split (64 and 24 bytes with `[CLS]` and `[SEP]`; 400 with whole words masked,
4025 masked bytes; 400 with random bytes masked, 3000 masked bytes), same
top-1 byte and mean KL divergence of the byte distribution:

| Model | Whole words masked | Random bytes masked |
|---|---|---|
| fp16 engine (8 builds, B200 and B300) | 99.1% to 99.6%, KL 4e-5 to 6e-5 | 99.0% to 99.5%, KL 6e-4 to 3.5e-3 |
| Transformers fp16 | 99.7%, KL 2e-5 | 99.7%, KL 2e-4 |
| Transformers bf16 | 96.9%, KL 1.3e-3 | 96.5%, KL 1.2e-2 |

No output is non-finite; the largest hidden-state value on the calibration
text is about 1400. bf16 engines lose more (96% same top-1 byte), so the
default is fp16. Kernel choice differs between fp16 builds and moves the
random-byte KL within the range above; float32 attention scores do not narrow
it.

## FP8 quantization study (not shipped)

No FP8 or NVFP4 checkpoint of `deepmind/language-perceiver` exists, so FP8 was
self-quantized from the original weights and measured against the fp16
default with TensorRT 11.5.0.63 on B200 and B300. Builds keep
`quantization=none`; there is no `--quantization fp8` option.

Recipe: per-tensor e4m3 weights (`amax / 448`) and static per-tensor input
scales (max calibration over 512 windows of the wikitext-103 validation
split, 64 and 16 bytes, 15% of the bytes masked) for the linears of the 26
latent self-attention layers;
`activation -> Quantize -> Dequantize(fp16) -> MatMul`, with an fp16
Dequantize for the weights too. The plans run real FP8 GEMMs: the MLP build
has 52 GEMMs with an FP8 input and an FP8 weight, and the LayerNorm and the
`dense1` GEMM write FP8 directly.

Engine call as the runtime makes it (enqueue to completion, no CUDA graph) and,
for reference, with a CUDA graph; same text sets as in [Precision](#precision):

| Build | B200 runtime / graph | B300 runtime / graph | Plan | Same top-1 byte, whole words / random bytes | KL, whole words / random bytes |
|---|---|---|---|---|---|
| fp16 (default) | 1.24 / 1.11 ms | 1.29 / 1.15 ms | 388 to 391 MiB | 99.3% / 99.0% to 99.5% | 6e-5 / 8e-4 to 3.5e-3 |
| FP8 MLP (dense1, dense2) | 1.21 / 1.05 ms (1.02x / 1.06x) | 1.38 / 0.97 ms (0.93x / 1.19x) | 309 MiB | 92.5% to 92.9% / 93.1% to 93.7% | 7.2e-3 to 7.6e-3 / 4.0e-2 to 4.4e-2 |
| FP8 all latent linears (+ q, k, v, output) | 1.16 / 1.03 ms (1.06x / 1.07x) | 1.44 / 0.91 ms (0.89x / 1.26x) | 213 MiB | 90.4% to 90.9% / 91.9% to 92.1% | 1.3e-2 / 6.3e-2 to 6.5e-2 |
| FP8 MLP of the 7 least sensitive layers (16 to 20, 24, 25) | 1.23 / 1.09 ms (1.00x / 1.02x) | 1.30 / 1.15 ms (0.99x / 1.00x) | 366 to 369 MiB | 97.2% to 97.4% / 97.5% to 97.6% | 1.0e-3 / 4.5e-3 to 5.1e-3 |

Speedups are against the fp16 default of the same job. No output is
non-finite. Transformers bf16 keeps the same top-1 byte for 96.5% to 96.9%,
so every FP8 build that is faster loses more than bf16; on the E2E inputs
the FP8 MLP build changes the top-1 byte of 2 of 9 masked positions (largest
logit error 1.1 against 0.04 to 0.11 for fp16).

Why it is not shipped:

- Quality: the loss is spread over all layers and comes from both the 8-bit
  weights and the 8-bit activations. A PyTorch fake-quant check reproduces the
  engine (MLP KL 0.041 against 0.038 to 0.044): weights alone give KL 0.030,
  activations alone 0.035, and the MLP of a single layer alone adds 0.0004 to
  0.015 (the whole fp16 engine: 0.0007 to 0.0035). Smaller activation scales
  (x0.5) clip and lose more (KL 0.26).
- Speed: at 256 latent rows the GEMMs are small. Without a CUDA graph FP8 is
  slower than fp16 on B300 (0.89x to 0.93x) and 2% to 6% faster on B200. With
  a CUDA graph FP8 gives 1.06x to 1.26x, but the runtime does not capture this
  engine in a graph.
- The subset with the smallest loss (the MLPs of the 7 least sensitive
  layers) still has 17 times the fp16 KL on whole words, keeps the same top-1
  byte for only 97.2% to 97.6%, and is not faster (0.99x to 1.02x); it saves
  6% of the plan.

NVFP4 was not built: FP8 already fails the quality bar, and 4-bit weights
lose more.
