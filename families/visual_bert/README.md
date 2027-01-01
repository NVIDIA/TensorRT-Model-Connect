# VisualBERT

This family supports [uclanlp/visualbert-vqa-coco-pre](https://huggingface.co/uclanlp/visualbert-vqa-coco-pre)
at revision `884aaef1fb6bed1429cae8c3abc314011a3a429f`. It builds a TensorRT
bundle from the checkpoint's local `config.json` and `pytorch_model.bin`, in fp16
by default; `precision="fp32"` builds the FP32 engine.
The checkpoint contains a bidirectional encoder, a masked-language-model head,
and a sentence–image relationship head.

Use `trtmc::TextRegionFeaturesToPretrainingScores` in `trtmc/features.hpp` or
the `text_region_features_to_pretraining_scores` C Task in `trtmc/features.h`.
Submit one tokenized sequence and a row-major float32 matrix with 2048
features per visual region. The caller supplies the tokenizer and visual
region extractor. The engine uses sequential text positions, optional binary
attention masks, optional segment IDs, and optional per-region text-position
alignment. Missing segment IDs select 0 for text and 1 for regions. An
alignment row may contain repeated text positions and uses `-1` for empty
slots. The runtime retains every input row in the output, including masked
rows.

The default profile supports up to 512 text tokens and 512 regions. Set
`max_sequence_length` at build time to lower the text limit. The Task returns
one row of raw vocabulary logits per text token and then one row per region,
plus raw `matching` and `non_matching` sentence–image relationship logits.

The family E2E tests compare both output heads with Hugging Face Transformers
using the same serialized request for both implementations. They exercise
default masks and segments, explicit text and region masks, and repeated and
empty alignment slots.

## Precision

The default engine runs the embeddings, residual stream, attention, projections
and both heads in fp16. Every layer norm takes its statistics in float32, the
additive attention mask is clamped to -10000 before the fp16 cast, and both
outputs leave the engine as float32, so the runtime and the bundle format are
the same for both precisions. The fp16 engine is built at TensorRT optimization
level 3; the FP32 engine keeps level 1.

Engine GPU time per call (median), TensorRT 11.5, `text tokens x regions`:

| Shape | B200 FP32 | B200 fp16 | B300 FP32 | B300 fp16 |
|---|---|---|---|---|
| 16 x 36 | 1.73 ms | 0.40 ms | 1.82 ms | 0.41 to 0.44 ms |
| 64 x 100 | 2.16 ms | 0.47 to 0.48 ms | 2.12 ms | 0.50 to 0.51 ms |
| 512 x 512 | 9.65 ms | 1.06 ms | 9.05 ms | 1.19 to 1.35 ms |

The plan shrinks from 517 to 260 MiB. Against the FP32 Transformers model on
WikiText-2 test passages with 15% of the tokens masked and synthetic region
features (400 short requests with 3305 masks, 32 long requests of 300 to 500
tokens and 100 to 400 regions with 2286 masks), the fp16 engine keeps the same
top token at 99.1% to 99.7% of the masks with a mean KL of at most 3.5e-5, the
masked-token accuracy is unchanged within 0.1 point, and no output is
non-finite.

The fp16 manifest (`visualbert-vqa-coco-pre-fp16`) runs the three E2E inputs
against the FP32 Transformers model with its own bounds: vocabulary logits
within 1.0 and relationship logits within 0.05 of the reference (measured at
most 0.28 and 0.013 on B200 and B300), and the same top masked token.

## FP8 quantization

No FP8 or NVFP4 checkpoint of this model exists, so `quantization="fp8"` (with
`precision="fp16"`) quantizes the original checkpoint while the engine is
built. The default stays unquantized fp16.

- Quantized: query, key, value (one shared input Quantize), `intermediate.dense`
  and `output.dense` of the 12 encoder layers (60 GEMMs). W8A8 with FP8 e4m3
  weights, one per-tensor weight scale (`max(abs(weight)) / 448`) and one static
  per-tensor input scale per projection; the Dequantize writes fp16.
- Kept fp16: the attention output projection (faster but larger error), the
  region projection, embeddings, layer norms, attention, GELU, the pooler and
  both heads.
- Every scale is computed at build time; no FP8 weight and no scale is stored.
  The input scales are `max(abs(input)) / 448` over a fixed, seeded calibration
  set run through an FP32 PyTorch copy of the encoder (about 4 s): 68 requests
  of `[CLS]`, random word pieces with 15% `[MASK]`, `[SEP]` and synthetic region
  features (64 short with 8 to 42 tokens and 1 to 36 regions, 4 long with 300 to
  500 tokens and 100 to 400 regions). The per-tensor scales are set by the
  layer-norm outlier channels and the GELU outputs of the checkpoint: this set
  gives the same quality as calibration on WikiText-2 text.

TensorRT 11.5, engine GPU time per call (median), `text tokens x regions`,
against the fp16 default (a range is the spread over three builds):

| GPU | Shape | fp16 | FP8 | Speedup |
|---|---|---|---|---|
| B200 | 16 x 36 | 0.40 ms | 0.38 ms | 1.06x |
| B200 | 64 x 100 | 0.47 to 0.48 ms | 0.45 to 0.47 ms | 1.03x to 1.07x |
| B200 | 512 x 512 | 1.05 to 1.06 ms | 1.01 ms | 1.04x to 1.06x |
| B300 | 16 x 36 | 0.41 to 0.42 ms | 0.35 to 0.39 ms | 1.05x to 1.20x |
| B300 | 64 x 100 | 0.50 to 0.51 ms | 0.43 to 0.44 ms | 1.17x to 1.20x |
| B300 | 512 x 512 | 1.34 to 1.35 ms | 0.99 to 1.01 ms | 1.33x to 1.37x |

The plan shrinks from 260 to 186 MiB. Quality against the FP32 Transformers
model on the WikiText-2 test passages of the Precision section (3305 masks in
400 short requests, 2286 in 32 long ones, synthetic region features):

| GPU | Requests | Same top token | Mean KL | Masked-token accuracy (FP32) |
|---|---|---|---|---|
| B200 | short | 93.4% | 0.010 | 35.1% (35.3%) |
| B200 | long | 92.3% | 0.013 | 20.4% (20.8%) |
| B300 | short | 93.5% | 0.010 | 35.2% (35.3%) |
| B300 | long | 92.4% | 0.013 | 20.4% (20.8%) |

No output was non-finite. Region features in these measurements are synthetic
(normal and rectified normal), as in the E2E tests; detector features were not
available.

The FP8 manifest (`visualbert-vqa-coco-pre-fp8`) runs the three E2E inputs
with these bounds: relationship logits within 0.15, vocabulary logits within
5.0 on rows whose mask is one and within 30 on every row, and the reference top
masked token within the FP8 top 2 (the FP32 top two tokens of the first input
differ by 0.02 logits). Builds with input scales x0.1 and x0.3 fail these
bounds.

NVFP4 was measured and not added (same build-time calibration, dynamic block-16
FP4 activations): MLP-only NVFP4 (query, key and value FP8) and NVFP4 on all 60
GEMMs were slower than FP8 and fp16 (16 x 36: 0.43 to 0.46 ms on B200 and 0.48 to
0.49 ms on B300) and had 8x to 11x the mean KL of FP8 (0.085 to 0.19), with 75%
to 82% of the masks keeping the FP32 top token.

