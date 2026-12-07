# ESMC

This family builds the ESMC protein encoders for the
`masked_text_to_token_scores` task:

| Checkpoint | Layers | Hidden | Heads | Intermediate | Revision |
|---|---|---|---|---|---|
| `biohub/ESMC-300M` | 30 | 960 | 15 | 2560 | `96a2d8d61654ac0c08881be44da6c867686449b9` |
| `biohub/ESMC-600M` | 36 | 1152 | 18 | 3072 | `5e366569e675ad5ae3512f66bf0b53ffe80ee83e` |

One engine returns the vocabulary logits for every row of a fixed window at
batch 1, in fp32 or fp16. The manifests use a 256-token window; the
checkpoints were trained to 2048 and a build may use any length up to that.

## What this checkpoint is

A pre-norm transformer whose tensor layout looks like a Llama, with five
differences from `families/esm` that each load every tensor and still run:

- **No projection bias anywhere.** Attention and MLP matrices carry a weight
  only, and the builder refuses a config that declares `attention_bias` or
  `mlp_bias`.
- **QK LayerNorm.** The query and the key are normalised after their
  projections and before the rotation, over the whole hidden width (960 or
  1152), not per head. Those two norms have a weight and no bias.
- **The MLP is SwiGLU**, `down(silu(gate(x)) * up(x))`, not
  `down(gelu(up(x)))`.
- **Every residual branch is divided by `sqrt(num_layers / 36)`** - 0.912871
  at 30 layers, exactly 1.0 at 36. Leaving it out is invisible on 600M and
  wrong on every row of 300M.
- **The masked-LM head keeps its own decoder.** `tie_word_embeddings` is false
  and `lm_head.decoder.weight` is in the file.

What is unchanged from a rotary pre-norm encoder: the closing norm is
weight-only (`esmc.norm` has no bias), positions enter only as a rotation
inside each layer (the checkpoint stores no position table and no
`inv_freq`), the rotation pairs the halves of a head, and the attention scale
multiplies the scores. Both layer norms and the QK norms take their statistics
in float32 at every precision: the residual stream reaches 1.0e+04, whose
square overflows float16.

## Tokenizer

`tokenizer.json` is a 33-entry BPE with no merges, no normaliser and no
pre-tokenizer, while the head is 64 columns wide. Three rules follow from it,
and the C++ tokenizer reproduces them:

- the added tokens (`<cls>`, `<pad>`, `<eos>`, `<unk>`, `<mask>`, and the chain
  break `|`) match whole and longest first, so `MK<mask>TV` is five ids;
- everything else is one id per character, so a residue string is one id per
  residue;
- a character outside the alphabet is one `<unk>` of its own - `mktv` is four
  `<unk>`s and a space is one `<unk>`, never dropped, and a multi-byte
  character is a single `<unk>`.

The bundle's `vocab.txt` is written at the engine's width: the 33 named tokens
in id order, then `<esmc_unused_33>` ... `<esmc_unused_63>` for the columns the
checkpoint's head has but the tokenizer does not name. No residue string
reaches those ids; they exist so the file's width matches the engine's.

The builder rejects special-token IDs whose vocabulary rows name a different
token or lie outside the vocabulary. Callers supplying token IDs directly
must use IDs in `[0, vocab_size)`; the pipeline rejects invalid IDs, including
ones beyond the truncation window, before executing the encoder.

## Validation

Measured on the three cases with the reference being `transformers==5.24.0`'s
`EsmcForMaskedLM` in fp32, no `trust_remote_code`. Hardware and stack: NVIDIA
A100-SXM4-40GB, TensorRT 11.1.0.106, CUDA 13.0, torch 2.12.0+cu130,
transformers 5.24.0, the repository's `Dockerfile.dev.x86-gpu` image. The same
engines were also measured on an NVIDIA L4 with the same image: fp32 4.2e-05
and fp16 1.1e-01 at the masked row, inside the same tolerances.

| | 300M fp32 | 300M fp16 | 600M fp32 | 600M fp16 |
|---|---|---|---|---|
| logit max abs at the masked row | 5.5e-05 | 1.3e-01 | 4.4e-05 | 4.7e-02 |
| logit max abs, all real rows | 9.9e-05 | 3.9e-01 | 6.1e-05 | 2.2e-01 |
| cosine at the masked row | 1.00000000 | 0.99999955 | 1.00000000 | 0.99999954 |
| masked token top-1 | matches | matches | matches | matches |
| engine plan | 1272 MiB | 638 MiB | 2196 MiB | 1100 MiB |
| build time on A100 | 20 s | 39 s | 21 s | 45 s |

The residual stream peaks at 1.03e+04 (300M) and 7.5e+03 (600M), which is why
every LayerNorm, including the two QK norms, takes its statistics in float32.

fp16 needs its own interpretation. The reference's own fp16 model is 1.1e-01
(300M) and 7.8e-02 (600M) away from its fp32 self, and the engines land in the
same range - the 300M engine is 1.2x the reference's own fp16 noise and the
600M engine is below it - so a tolerance below that would fail a correct
build. The fp16 gate in `tests/test_e2e.py` is 3.0e-01, a 2.4x to 6.4x margin
over a correct build, and it rejects the O(1) structural breaks; it cannot
separate the weakest break (a dropped residual scale, 1.5e-01 in fp16) from
fp16 noise. The fp32 case gates that one, and
`test_fp32_gate_rejects_unscaled_residuals` builds it to keep the claim
measured rather than argued.

For direct E2E runs, `TRTMC_ESMC_MODEL_DIR` may select a local checkpoint.
Its model type and published layer count, hidden width, head count, and MLP
width must match the selected manifest's 300M or 600M variant. This check
does not attest a copied directory's revision; the default Hugging Face cache
path resolves the manifest's pinned revision. A 600M override cannot qualify
300M or skip its residual-scale regression gate.

An offline fp64 NumPy transcription of the graph in this family agrees with the
same reference to 1.6e-04 on every row of the 300M case, which is the fp32
rounding gap rather than a formula difference. The same transcription - not an
engine - measured the structural breaks the fp32 tolerance is chosen against,
all at the masked row: a dropped residual scale 5.2e-02, an erf-gelu MLP
6.2e+00, a tied decoder 2.0e+01, a per-head QK norm 2.0e+01, and no QK norm at
all 2.2e+01.

The bundle's C++ tokenizer was checked against the reference `tokenizer.json`
on the published vocabulary over 300 random strings (residues, whitespace,
unknown characters, multi-byte characters, partial special tokens): every id
matched.

Precisions:

- **fp16** is the default (both manifests' cases are pre-merge). Its gate is
  `_FP16_LOGIT_TOLERANCE`, with the caveat above. On 500 held-out UniRef50
  sequences (window 256, 15% `<mask>`, 13,583 masked residues; B300, TensorRT
  11.4) the 300M fp16 engine has masked-residue accuracy 34.82% and perplexity
  8.000, the same as the float32 Transformers model, KL 4e-5. A 256-token
  window takes 1.28 ms instead of 6.80 ms in fp32 on B300 (B200: 1.48 ms
  instead of 7.05 ms) and the plan is 639 MiB instead of 1,272 MiB.
- **fp32** is built with `--precision fp32` and pre-merge as well. Its gate is
  `_LOGIT_TOLERANCE` in `tests/test_e2e.py`.
- **bf16** is not built. The checkpoints were trained in bf16, but this family
  builds the two precisions above only.
- **fp8** is not implemented; see "FP8 quantization study (not shipped)".
  The builder refuses any quantization other than none.

## FP8 quantization study (not shipped)

An FP8 (W8A8) engine was built from the original checkpoint with the recipe
of the small-encoder guideline (ModelOpt and Edge-LLM public recipes):
q/k/v (one shared input scale), the attention output, gate/up (one shared
input scale) and down of all layers in FP8 e4m3; weights quantized at build
time with one scale per output row (`amax / 448`); static per-tensor input
scales calibrated with forward pre-hooks (`max(abs(input)) / 448`, the
ModelOpt max statistic) on the float32 Transformers model over the first 512
sequences of a fixed shuffle of `agemagician/uniref50` (revision
`cc382ac6`, `data/test/test_00.csv`) with 15% `<mask>`. The embedding, norms,
rotation, attention and head stayed fp16. Quality was measured on the next
500 sequences of the same shuffle (13,583 masked residues), against the
float32 Transformers model. ESMC-300M, 256-token window, B300:

| TensorRT | fp16 | FP8 | FP8 result |
|---|---|---|---|
| 11.4.0.106 | 1.28 ms | 1.22 ms | every output non-finite |
| 11.1.0.106 | 1.30 ms | 1.42 ms | finite: masked-residue accuracy 34.65% (fp16 34.91%, float32 reference 34.82%), perplexity 8.056 (fp16 8.001), KL 0.008 |

On TensorRT 11.4 the engine returns non-finite logits for every input. This
stays the same with only one projection kind in FP8 (only q/k/v, only the
attention output, only gate/up or only down), with a float32 Dequantize,
with a float32 input to the Quantize, with one weight scale per tensor and
with the weight transposed before the MatMul. The same graph is finite on
TensorRT 11.1, but there it runs at 0.92x the speed of fp16. The plan would
shrink from 639 MiB to 323 MiB (325 MiB on TensorRT 11.1).

FP8 is not shipped because TensorRT 11.4, the target, returns non-finite
logits. Retry it with the next TensorRT release.

## Known limitations

- Safetensors checkpoints only (`model.safetensors` or a
  `model.safetensors.index.json` shard set). A `pytorch_model.bin` is refused
  by name rather than converted on the fly.
- Single-chain inputs. The reference can take a `sequence_id` tensor and mask
  attention between chains; that input is not part of this Task and is not
  exposed here, so a multi-chain string is scored as one chain.
- Batch 1, and no tensor or context parallelism.
- No AIPerf reference adapter. `families/esm/reference/adapter.py` was left out
  on purpose; a profiling adapter can be added when it is needed.
