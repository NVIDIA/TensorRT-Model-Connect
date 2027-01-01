# CPM-Ant-10B

This family implements `text_continuation` for
[openbmb/cpm-ant-10b](https://huggingface.co/openbmb/cpm-ant-10b)
at revision `3b53c0f95f625de6ae676f9edf2cc65930f8b4b8`. It builds an
fp16 TensorRT engine (`--precision fp32` for FP32) for one GPU and one
sequence at a time.

Tokenize the prefix with Transformers `CpmAntTokenizer` and supply the
unpadded IDs using the TextContinuation token input, or `--token-ids`
in the native CLI. Include the tokenizer's BOS token. The runtime inserts
the trained prompt and returns only the generated IDs and decoded text.
Generation is greedy and stops at EOS or `max_new_tokens`. Padding and
trained-prompt IDs are excluded from generated tokens.

The default capacity is 2,048 total positions, including the 32 trained
prompt tokens. For a prefix of length N and M requested new tokens,
the engine needs 32 + N + M - 1 positions. Set `max_sequence_length`
to reduce the cache footprint.

## Precision

The default build is fp16: the projections, the attention products, the
LM head and the KV cache are fp16; the residual stream, the RMS norms, the
position bias and the softmax stay FP32. `--precision fp32` builds the FP32
engine (TF32 off), which matches FP32 Transformers.

TensorRT 11.5.0.63, engine GPU time (prefill of a 96-token prompt, decode
step at about 100 cached tokens, default capacity 2,048):

| GPU | Build | Prefill | Decode step | Plan |
|---|---|---|---|---|
| B200 | FP32 | 58.9 ms | 8.85 ms | 35.5 GiB |
| B200 | fp16 | 7.22 ms | 5.79 ms | 17.8 GiB |
| B300 | FP32 | 57.2 ms | 8.86 ms | 35.5 GiB |
| B300 | fp16 | 8.50 ms | 5.95 ms | 17.8 GiB |

Quality: 40 Chinese Wikipedia passages, 48-token prefix, then 32 tokens
teacher-forced through the cache, against FP32 Transformers: fp16 mean KL
2e-5 to 3e-5, top-1 agreement 99.8 to 99.9%, perplexity 436.3 to 436.4
vs 436.36 (FP32 engine: identical to Transformers). Transformers itself in
fp16 gives KL 9e-6 on the same data.

The fp16 graph masks attention with a finite score (-30000) instead of
-inf: with -inf, TensorRT 11.5 computes this fp16 attention wrongly (KL 0.23,
top-1 agreement 73%).

## FP8 quantization

`--precision fp16 --quantization fp8` builds the transformer projections as
FP8 (e4m3) GEMMs. No FP8 or NVFP4 checkpoint of CPM-Ant exists, so the build
quantizes the original checkpoint; nothing quantized and no scale is stored.

- Quantized, in all 48 layers: query, key and value (one shared input
  scale), attention output, the two FFN input projections (`w_0`, `w_1`,
  one shared input scale) and the FFN output projection. Embeddings, norms,
  attention products, position bias and LM head stay as in fp16.
- Weights: one per-tensor scale per projection, `max(abs(weight)) / 448`,
  computed from the checkpoint during the build.
- Activations: one static per-tensor scale per projection input,
  `max(abs(input)) / 448`. The build first builds an fp16 engine of the same
  graph that also outputs the largest input of every projection, runs the
  family's calibration text (`calibration_text.txt`, 24 Chinese paragraphs
  written for this family, each as a prefill plus 16 greedy decode steps,
  and windows of up to the engine capacity over all of them), then builds
  the FP8 engine from those maxima. This adds about three minutes and a
  second engine build; the FP8 build needs a CUDA device, as any build does.

TensorRT 11.5.0.63, same measurement as above:

| GPU | Build | Prefill | Decode step | Plan |
|---|---|---|---|---|
| B200 | fp16 | 7.22 ms | 5.79 ms | 17.8 GiB |
| B200 | FP8 | 5.65 ms | 4.46 ms | 9.1 GiB |
| B300 | fp16 | 8.50 ms | 5.95 ms | 17.8 GiB |
| B300 | FP8 | 5.50 ms | 4.05 ms | 9.1 GiB |

Quality on the same 40 passages against FP32 Transformers: mean KL
0.0066 to 0.0067 (fp16: 3e-5), top-1 agreement 93.7 to 93.9%, perplexity
437.7 to 438.0 vs 436.36. No output was non-finite. Keeping the FFN output projection of the
layers with the largest inputs (0 to 5 and 47) in fp16 does not help (KL
0.0063).

NVFP4 was measured on B200 and is not offered: with the FFN in NVFP4
(attention FP8) the decode step is 1.12x faster than FP8, but the mean KL
is 0.048, 7x the FP8 loss (gate/up only: 0.030; every projection: 0.083).
