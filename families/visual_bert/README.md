# VisualBERT

This family supports [uclanlp/visualbert-vqa-coco-pre](https://huggingface.co/uclanlp/visualbert-vqa-coco-pre)
at revision `884aaef1fb6bed1429cae8c3abc314011a3a429f`. It builds a TensorRT
FP32 bundle from the checkpoint's local `config.json` and `pytorch_model.bin`.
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
