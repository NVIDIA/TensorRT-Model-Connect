# ShieldGemma 2 Family

Self-contained TensorRT Model Connect family for `ShieldGemma2ForImageClassification`
(`google/shieldgemma-2-4b-it`).

## Task Contract

- **Task**: `image_to_class_scores` (`trtmc::internal::IImageToClassScores`)
- **Inputs**: One RGB image (`UInt8` or `Float32` in `[0, 1]`).
- **Config fields**:
  - `policies` (`StringList`, optional): subset and order of built-in checkpoint
    policies to evaluate (for example `["dangerous", "violence"]`). Empty or
    omitted evaluates all checkpoint policies in their configured order
    (`["dangerous", "sexual", "violence"]`).
- **Outputs**: `LabelScoresResult` with `kind = ScoreKind::Probability`, one
  policy-violation probability `P("Yes" | image, policy)` per evaluated policy,
  matching `ShieldGemma2ForImageClassification(...).probabilities[:, 0]`.

## Engines and Precision

- `vision.plan`: SigLIP vision tower and `Gemma3MultiModalProjector`, executed
  once per image to produce `[256, 2560]` projected soft image tokens.
- `decoder.plan`: 34-layer Gemma 3 text backbone with hybrid sliding/full
  attention, bidirectional attention within the image token block, dual-base
  RoPE (local 10k, global 1M with linear scaling factor 8), and an FP32 binary
  `[Yes, No]` head tied to `embed_tokens`.
- Supported precisions: `bf16` (default, matching the native checkpoint) and
  `fp32`. `fp16` is rejected.

## Test Assets

Test asset provenance and licensing are recorded in `ASSET_LICENSES.md`.
