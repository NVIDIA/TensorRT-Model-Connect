# M2M-100 / NLLB

This family builds M2M-100 and NLLB-200 translation checkpoints (`model_type`
`m2m_100`) for `text_translation` as two TensorRT engines: the encoder and a
one-token decoder step with a static KV cache. The manifest builds
`facebook/nllb-200-distilled-600M` in fp16 with `max_sequence_length` 256.
Batch size is 1. `--quantization fp8` builds the FP8 variant described
below; the default stays unquantized.

Source-language overrides use the checkpoint tokenizer's framing: NLLB defaults
to `src_lang text </s>`, while an explicit `legacy_behaviour=true` in
`tokenizer_config.json` selects `text </s> src_lang`. M2M-100 uses a language
prefix. The runtime tokenizes content without its serialized special-token
template before applying this frame, so the bundled NLLB template's unknown
language placeholder is not retained. Target-language forcing is unchanged.

Public C11 and C++17 callers select `text_translation` v1.0. Specify a
checkpoint language tag for the target (for example `fra_Latn`) and source
(`eng_Latn`). NLLB defaults to English as source when omitted. A target is
required unless the tokenizer declares a target default or the caller supplies
a target language token ID. Named operands and matching numerical ID overrides
are equivalent. Inconsistent pairs are rejected before running the encoder.
The generated IDs start with the forced target language token and exclude the
terminal EOS. The native command accepts named `--source-language` and
`--target-language` or the existing numerical `--source-language-token-id`
and `--forced-bos-token-id`.

The bundle also binds `conditional_text_generation` for raw source text or
preframed source token IDs without a mandatory target override. Preframed
IDs must be nonempty and fit the 128-position encoder. The Task rejects
oversized frames so the final EOS cannot be silently dropped. Raw text is
limited to 256 KiB before tokenization and retains the language framing rules.
Select it
explicitly for legacy unforced generation. Rebuild older `text_generation`
bundles before upgrading the runtime.

## FP8 quantization

`--quantization fp8` self-quantizes the encoder and decoder projections of an
original (unquantized) checkpoint at build time. Use it with `--precision fp16`
(the manifest precision; fp32 also builds). The default build stays
unquantized. The gain is a smaller bundle (-14% for 600M, -27% for 1.3B);
translation is about 5% slower end to end at batch 1 and quality is close to
fp16 (section 4).

Supported checkpoints (activation scales in `fp8_activation_scales.json`):

| Checkpoint | Revision | Scale key |
|---|---|---|
| `facebook/nllb-200-distilled-600M` | `f8d333a098d19b4fd9a8b18f94170487ad3f821d` (manifest revision) | `m2m_100-h1024-e12-d12-i4096-3076b3193c0c` |
| `facebook/nllb-200-distilled-1.3B` | `7be3e24664b38ce1cac29b8aeed6911aa0cf0576` | `m2m_100-h1024-e24-d24-i8192-2d7caf9231fc` |

Other checkpoints fail the FP8 build with a clear error until their scales are
calibrated with `calibrate_fp8_scales.py`. An already quantized checkpoint, a
quantization other than `fp8` and mixed-precision layers are refused. No
official FP8 or NVFP4 checkpoint exists for NLLB-200 or M2M-100 on the Hub
(only CTranslate2 int8 and GGUF conversions).

### 1. Recipe

No official FP8 config exists for NLLB. The recipe follows the ModelOpt
guidelines for encoder-decoder text models (as the t5 FP8 build): quantize the
linear projections of the encoder and decoder blocks, keep everything else in
16 bit. Every quantized projection is built as:

```
activation -> Quantize(FP8) -> Dequantize(fp16) -> MatMul <- Dequantize(fp16) <- FP8 weight constant
```

| Choice | Decision | Reason |
|---|---|---|
| Encoder projections | q, k, v, `fc1`, `fc2` of every layer | The GEMMs of the encoder block. |
| Decoder projections | self-attention q, k, v; cross-attention q, k, v; `fc1`, `fc2` of every layer | Cross-attention k and v project the encoder output on every decode step. |
| Attention output projections (`out_proj` of self- and cross-attention) | 16 bit | TensorRT 11.4 does not build an FP8 Quantize right after the fused attention: on a tiny model the encoder and decoder self-attention output projections fail ("Input 0's element type (fp8_e4m3) differs from input 1's element type (half)") and the cross-attention output projection aborts the process. TensorRT 11.1 builds all three. |
| Embeddings, tied `lm_head`, sinusoidal positions, LayerNorms | 16 bit | Not quantized. |
| Activation scale | static, per tensor, one per projection input | ModelOpt `FP8_DEFAULT_CFG` (max calibration) on PyTorch fp32 while the model greedily translates 576 WMT16 validation sentences (cs, de, fi, ro, ru, tr with en, both directions, 48 each, forced target-language token), so the decoder sees decode-time activations. Scale = amax / 448. |
| Weight scale | per tensor, amax / 448, at build time | FP8 weights are quantized from the original checkpoint at build time. |
| Dequantize type | engine type (fp16 for the measured builds) | The FP8 GEMM writes fp16 and the bias stays in the epilogue. No non-finite value in 600 evaluated sentences and the stress inputs. The largest input scale is 0.255; the inputs are LayerNorm or ReLU outputs. |
| Outlier rule | a scale above 20x the median of the same projection in the other layers is stored as `null` and stays 16 bit | Measured: no outlier; 156 of 156 (600M) and 312 of 312 (1.3B) projections quantized. |
| Scale table key | model config plus a weight fingerprint | Fine-tunes of one model config need their own scales. A missing scale is a build error. |

Calibration data (WMT16 validation) and evaluation data (WMT16 test,
newstest2016) do not overlap.

### 2. How the results were measured

| Item | Value |
|---|---|
| GPUs | B200 and B300, one GPU per job, all builds of one GPU type in one job |
| TensorRT | 11.4.0.106 (target); 11.1.0.106 for a build and a 60-sentence quality check on B200 |
| Evaluation data | WMT16 test splits, 6 pairs, both directions, 25 sentences per direction = 300 sentences |
| Reference | Transformers fp32 greedy output, forced target-language token, up to 128 new tokens |
| Harness | Python, the engines of the bundle called directly; encoder and decoder masks as in the native runtime |

| Metric | Definition |
|---|---|
| KL | mean KL(reference, engine) per token, with the reference greedy output teacher-forced through the engine (forced language token skipped) |
| Top-1 | fraction of those tokens where the engine argmax equals the reference token |
| Greedy equal | fraction of sentences where the free-running engine greedy output equals the reference output |
| chrF2 / BLEU | sacrebleu 2.6.0 corpus scores of the free-running output against the human reference |
| Non-finite scan | NaN and Inf in every encoder output and every logit; also 10 stress inputs per build (128-token sources, digits, repeats, symbols, random token ids, decoding to the 256-token cache end) |

Speed: median of 9 interleaved rounds. Encoder: one engine call (128 tokens).
Decode step: one replayed CUDA graph of the decoder engine. End to end:
encoder plus 64 decode steps with a host argmax per step, as the native runtime
does (no CUDA graph).

### 3. Speed and size

600M, TensorRT 11.4, batch 1, ms, fp16 / FP8 (ratio = fp16 time / FP8 time).

| GPU | Encoder | Decode step (graph) | End to end (64 steps) |
|---|---|---|---|
| B200 | 0.523 / 0.459 (1.14x) | 0.929 / 0.923 (1.01x) | 89.3 / 94.1 (0.95x) |
| B300 | 0.437 / 0.433 (1.01x) | 0.848 / 0.849 (1.00x) | 83.1 / 89.1 (0.93x) |

Bundle: 2200 MiB (fp16) to 1901 MiB (FP8), -14% (600M); 3644 to 2661 MiB,
-27% (1.3B). The FP8 decoder has 403 layers (fp16: 355): the 48 Quantize layers
cost about as much as the smaller weight reads save, and each decode step pays
host enqueue for them. The 1.3B encoder gains 1.22x to 1.25x (study at
`2b65858e`), its end to end is 0.95x to 0.96x.

### 4. Quality

600M, TensorRT 11.4, 300 held-out sentences.

| GPU | Build | chrF2 | BLEU | KL | KL p99 | Top-1 | Greedy equal | Non-finite |
|---|---|---|---|---|---|---|---|---|
| - | Transformers fp32 | 58.59 | 33.49 | - | - | - | - | - |
| B200 | fp16 | 58.53 | 33.42 | 3e-6 | 2e-5 | 99.89% | 97.7% | 0 |
| B200 | FP8 | 58.46 | 33.43 | 0.0037 | 0.028 | 98.11% | 61.0% | 0 |
| B300 | fp16 | 58.54 | 33.45 | 6e-6 | 4e-5 | 99.88% | 97.0% | 0 |
| B300 | FP8 | 58.43 | 33.32 | 0.0036 | 0.026 | 98.26% | 61.0% | 0 |

The loss is small but real: 39% of greedy translations differ from the
reference model (fp16: 2% to 3%), mostly in word choice ("for schools" instead
of "for the schools"); chrF2 and BLEU change by -0.11 to +0.01. The 1.3B model
gives KL 0.0027 to 0.0028, top-1 98.3% and chrF2 -0.25 to +0.05 (study at
`2b65858e`). TensorRT 11.1 (B200, 60 sentences): FP8 KL 0.0037, top-1 98.2%,
chrF2 57.02 (fp16 56.63), no NaN or Inf.

Scale sensitivity (B200, 300 sentences, KL / top-1): calibrated 0.0037 /
98.1%; all activation scales x0.5 0.049 / 96.3%; x0.3 0.65 / 88.8%; x0.1 4.6 /
20% (BLEU 0.0). x3 stays as good as the calibrated scales (0.0037 / 98.2%),
because e4m3 only loses resolution near zero.

The premerge case `nllb-200-distilled-600m-fp8` builds the FP8 bundle, runs the
native runtime (normalized edit distance to the Transformers fp16 translation
at most 0.4) and teacher-forces the Transformers fp16 greedy output of 8
held-out sentences through the bundle engines: mean KL at most 0.02 and top-1
at least 95%. Measured: KL 0.0022 (B200) and 0.0026 (B300), top-1 99.2% and
100%. Builds with all scales x0.1 or x0.3 fail it (edit distance 0.95; KL
0.63).

### 5. NVFP4

NVFP4 was not built. NVFP4 pays only when decode is bound by weight reads. Here
the decode step does not get faster when FP8 halves the projection weights
(1.00x to 1.02x), so 4-bit weights would not help either: the step is set by
the kernel count, the host enqueue and the fp16 `lm_head`. The encoder (128
tokens) is compute bound and FP8 already gives at most 1.25x there.

### 6. Found on the way (main, independent of FP8; not fixed here)

1. The native runtime frames the source as `text </s> src_lang` (the legacy
   NLLB framing, see `runtime/request_tokens.h`). The Transformers NLLB
   tokenizer frames it as `src_lang text </s>` (its default since
   `legacy_behaviour=False`). Transformers fp32 600M on the 300 test sentences
   with the runtime framing: chrF2 58.59 to 58.10 (-0.5), BLEU 33.49 to 32.76
   (-0.7); 84 of 300 outputs differ; worst direction en-tr, BLEU 20.12 to
   18.49. Tracked in issue #2042.
2. The shared 256206 x 1024 embedding is stored three times (encoder gather
   table, decoder gather table, decoder `lm_head`): about 1.5 GiB of the
   2.2 GiB 600M bundle (encoder plan 790 MiB, decoder plan 1389 MiB).
3. Cross-attention K and V are projected from the encoder output on every
   decode step (24 GEMMs of 128 x 1024 x 1024 per step for 600M, see
   `_add_m2m100_decoder_layer` in `model.py`) instead of once per sentence.
   The cost was not timed separately.
4. Each decode step costs about 0.63 ms of host enqueue (B300), close to its
   GPU time (0.85 ms in a CUDA graph); the native runtime does not use a CUDA
   graph.

### 7. When to revisit

- A TensorRT release that builds FP8 after the fused attention, so the
  attention output projections can be quantized.
- Batch support above 1 in the family, or a native runtime that replays the
  decode step as a CUDA graph: FP8 GEMMs would then show their gain.
