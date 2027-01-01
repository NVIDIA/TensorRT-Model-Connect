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

