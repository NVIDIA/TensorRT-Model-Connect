# Marian

This family builds Marian (OPUS-MT) translation checkpoints (`model_type`
`marian`) for `conditional_text_generation` as two TensorRT engines: the encoder and a
one-token decoder step with a static KV cache. The CLI default precision is
fp32. The `Helsinki-NLP/opus-mt-en-ru` manifests use fp16 on one GPU
and fp32 on four tensor-parallel ranks. Both use batch size 1 and
`max_sequence_length` 256.
`--quantization fp8` builds the FP8 variant described below; the default stays
unquantized.

The public C11 and C++17 `conditional_text_generation` v1.0 Task takes raw
source text or encoder token IDs and returns generated target text and token
IDs. The Task accepts the server's raw completion setting
`use_chat_template=false`. Raw text can contain up to 256 KiB of UTF-8 data.
Both source forms use the fixed encoder prefix, truncating longer inputs
to the bundle's source capacity. The checkpoint determines the translation direction. The default target
limit is 128 tokens, and `eos_token_id` may override the target stop token.
Use `top_k=1` or zero temperature for greedy decoding. The repetition penalty
must be 1. The decoder selects argmax and stops at EOS, the target limit or the fixed
cache capacity. Rebuild older `text_generation` bundles to use this runtime.

## FP8 quantization

`--quantization fp8` self-quantizes the encoder and decoder projections of an
original (unquantized) checkpoint at build time. Use it with `--precision fp16`
(fp32 also builds); tensor-parallel builds are fp32 only and refuse FP8. The
default build stays unquantized. The gain is a smaller bundle (278 MiB fp16 to
241 MiB, 424 MiB fp32); end to end translation is as fast as the fp32 CLI
default and 6% to 9% slower than fp16, and the quality loss is small but
visible (section 3).

Supported checkpoint: `Helsinki-NLP/opus-mt-en-ru` at
`bb09c99d180016eac6819df3dae68edb1690fdee` (manifest revision). Other
checkpoints fail the FP8 build with a clear error until their scales are
calibrated with `calibrate_fp8_scales.py`. An already quantized checkpoint, a
quantization other than `fp8`, tensor parallelism and mixed-precision layers are
refused. No official FP8 or NVFP4 checkpoint exists for the OPUS-MT models on
the Hub (only CTranslate2 int8 and ONNX int8 conversions).

### 1. Recipe

No official FP8 config exists for Marian. The recipe follows the ModelOpt
guidelines for encoder-decoder text models (as the t5 and m2m_100 FP8 builds):
quantize the linear projections of the encoder and decoder blocks, keep
everything else in 16 bit. Every quantized projection is built as:

```
activation -> Quantize(FP8) -> Dequantize(engine type) -> MatMul <- Dequantize(engine type) <- FP8 weight constant
```

| Choice | Decision | Reason |
|---|---|---|
| Encoder projections | q, k, v, `fc1`, `fc2` of every layer | The GEMMs of the encoder block. |
| Decoder projections | self-attention q, k, v; cross-attention q, k, v; `fc1`, `fc2` of every layer | Cross-attention k and v project the 512-row encoder output on every decode step. |
| Attention output projections (`out_proj` of self- and cross-attention) | 16 bit | TensorRT 11.4 does not build an FP8 Quantize right after the fused attention: on a tiny model the encoder and decoder self-attention output projections fail ("Input 0's element type (fp8_e4m3) differs from input 1's element type (half)") and the cross-attention output projection aborts the process. TensorRT 11.1 builds all three. |
| Embeddings, tied `lm_head`, sinusoidal positions, LayerNorms | engine type | Not quantized. |
| Activation scale | static, per tensor, one per projection input | ModelOpt `FP8_DEFAULT_CFG` (max calibration) on PyTorch fp32 while the model greedily translates 512 English sentences of the WMT16 ru-en validation split (newstest2015), up to 128 new tokens, so the decoder sees decode-time activations. Scale = amax / 448, range 0.012 to 0.164. |
| Weight scale | per tensor, amax / 448, at build time | FP8 weights are quantized from the original checkpoint at build time. |
| Dequantize type | engine type (fp16 or fp32) | No non-finite value with the fp16 Dequantize (section 3). |
| Outlier rule | a scale above 20x the median of the same projection is stored as `null` and stays 16 bit | Measured: no outlier, 78 of 78 projections quantized. |
| Scale table key | model config plus a weight fingerprint | A missing scale is a build error. |

Calibration data (WMT16 validation) and evaluation data (WMT16 test,
newstest2016) do not overlap.

### 2. Speed and size

TensorRT 11.4, batch 1, ms, median of 9 interleaved rounds. Encoder: one
engine call (512 positions). Decode step: one replayed CUDA graph. End to end:
encoder plus 64 decode steps with a host argmax per step, as the native runtime
does.

| GPU | Build | Encoder | Decode step | End to end | Bundle |
|---|---|---|---|---|---|
| B200 | fp32 (CLI default) | 1.156 | 0.439 | 45.1 | 424 MiB |
| B200 | fp16 (manifest) | 0.296 | 0.411 | 40.7 | 278 MiB |
| B200 | FP8 (fp16 engine) | 0.304 | 0.407 | 45.0 | 241 MiB |
| B300 | fp32 (CLI default) | 1.123 | 0.411 | 42.9 | 424 MiB |
| B300 | fp16 (manifest) | 0.271 | 0.410 | 39.1 | 278 MiB |
| B300 | FP8 (fp16 engine) | 0.274 | 0.389 | 41.7 | 241 MiB |

End to end, FP8 is 1.00x (B200) and 1.03x (B300) of the fp32 default and
0.91x and 0.94x of fp16. The model is small (hidden 512, 6 + 6 layers): the
decode step is bound by the kernel count and the host, and FP8 adds 26 Quantize
layers to the decoder.

### 3. Quality

TensorRT 11.4, 300 held-out sentences (WMT16 ru-en test, English to Russian),
reference Transformers fp32 greedy output. KL is the mean KL(reference,
engine) per token with the reference output teacher-forced; top-1 is the
fraction of those tokens where the engine argmax equals the reference token;
greedy equal is the fraction of free-running translations equal to the
reference; chrF2 and BLEU are sacrebleu 2.6.0 scores against the human
reference.

| GPU | Build | chrF2 | BLEU | KL | KL p99 | Top-1 | Greedy equal | Non-finite |
|---|---|---|---|---|---|---|---|---|
| - | Transformers fp32 | 54.49 | 28.23 | - | - | - | - | - |
| B200 | fp16 | 54.54 | 28.29 | 4e-6 | 2e-5 | 99.86% | 96.0% | 0 |
| B200 | FP8 | 54.27 | 27.82 | 0.0057 | 0.039 | 97.65% | 55.3% | 0 |
| B300 | fp16 | 54.55 | 28.34 | 6e-6 | 4e-5 | 99.87% | 96.3% | 0 |
| B300 | FP8 | 54.59 | 28.21 | 0.0057 | 0.038 | 97.79% | 54.3% | 0 |

The loss is small but clear: KL is about 1500x that of fp16, top-1 drops by
2.1 points, BLEU by 0.1 to 0.5, and 45% of greedy translations differ from the
reference model (fp16: 4%). No NaN or Inf in 600 evaluated sentences and in 9
stress inputs per build (512-token sources, digits, repeats, symbols, random
token ids, decoding to the cache end).

Scale sensitivity (300 sentences): all activation scales x0.1 breaks the model
(KL 4.1, top-1 26%, BLEU 0.5); x3 stays as good as the calibrated scales
(KL 0.0058 to 0.0060), because e4m3 only loses resolution near zero.

### 4. Premerge check

The premerge case `marian-en-ru-fp8` builds the FP8 bundle, runs the native
runtime (normalized edit distance to the Transformers fp32 translation at most
0.6) and teacher-forces the Transformers fp32 greedy output of 8 held-out
sentences through the bundle engines: mean KL at most 0.03 and top-1 at least
93%. Measured (B200 / B300): KL 0.0036 / 0.0045, top-1 98.1% / 99.1%, edit
distance 0.44 / 0.0 (B200 writes the synonym "Дом чудесный." for "Дом
замечательный."). Builds with all scales x0.1 or x0.3 fail it (edit distance
0.94 and 0.72; x0.3 KL 0.58, top-1 78%); x0.5 gives KL 0.073 and fails too; x3
passes (KL 0.0047 to 0.0052).

### 5. NVFP4

NVFP4 was not built. NVFP4 pays only when decode is bound by weight reads. Here
the decode step does not get faster when FP8 halves the projection weights
(0.98x to 1.04x): with hidden 512 every projection weight is 0.25 to 1 MiB and
the step is set by the kernel count, the host and the 16-bit `lm_head`. The
encoder is too small for FP8 to gain, so 4-bit weights would not help either.

### 6. Found on the way (main, independent of FP8; not fixed here)

1. The encoder always runs at `max_position_embeddings` (512) positions,
   whatever the source length, and the decoder projects cross-attention K and V
   from the full 512-row encoder output on every decode step (12 GEMMs of
   512 x 512 x 512 plus 12 fp32 to fp16 casts of 512 x 512 per step), instead
   of once per sentence for the real source length. Held-out sources are about
   30 tokens. The cost was not timed separately. See `_build_marian_encoder`
   and `_add_marian_decoder_layer` in `model.py` and `run_encoder` in
   `runtime/plugin.cpp`.
2. The shared 62518 x 512 embedding is stored three times (encoder gather
   table, decoder gather table, decoder `lm_head`): about 183 MiB of the
   278 MiB fp16 bundle (encoder plan 99 MiB, decoder plan 172 MiB).
3. OPUS-MT "tc-big" checkpoints did not load (missing stored position table,
   ReLU activation); #2066 fixed that. They have no FP8 scales yet, so an FP8
   build of them fails with the missing-scale error.

### 7. When to revisit

- A TensorRT release that builds FP8 after the fused attention and gives a
  decode-step gain at batch 1.
- Batch support above 1 in the family.
- After the encoder runs at the real source length and cross-attention K and V
  are computed once per sentence (section 6), retest: the decode step then has
  less fixed work.
