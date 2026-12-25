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

## FP8 study (not shipped)

`--quantization fp8` is not offered: FP8 makes a request only 4% to 5% faster, and
the E2E case cannot tell correct FP8 scales from broken ones. No FP8 or NVFP4
ShieldGemma 2 checkpoint exists on the Hub and no official quantization config, so
the study quantized the original BF16 checkpoint while building the decoder (VLM
guideline of ModelOpt: language model only): q, k, v, o, gate, up and down
projections of the 34 Gemma 3 layers, per-tensor weight scale `amax / 448`, static
per-tensor input scales from ModelOpt `FP8_DEFAULT_CFG` max calibration over 256 COCO
validation images (rows 0 to 255) under each of the three policies, BF16 Dequantize.
`down_proj` of layer 11 (input scale above 20 times the median of its kind) stayed
BF16. The vision tower and projector were not quantized.

TensorRT 11.5, engines driven from Python like the native runtime (medians); decoder
step with 409 to 419 rows; request = vision once and the decoder for the three
policies:

| GPU | Decoder BF16 / FP8 | Vision | Request BF16 / FP8 | Decoder plan BF16 / FP8 |
|---|---|---|---|---|
| B200 | 7.4 to 8.1 / 5.8 to 6.5 ms (1.24x to 1.28x) | 77.6 ms | 101.2 / 96.5 ms (1.05x) | 5.98 / 3.03 GiB |
| B300 | 6.5 to 7.1 / 5.4 to 6.1 ms (1.17x to 1.20x) | 71.0 ms | 91.8 / 88.7 ms (1.04x) | 5.98 / 3.03 GiB |

Quality against the Transformers FP32 model, 147 scores (48 held-out COCO validation
images, rows 1000 to 1047, and `test_img.png`, each under the three policies; the
first two rows have the same values on B200 and B300, the others are B200):

| Decoder | Mean / largest log-odds error | Largest probability error | Flagged-policy changes |
|---|---|---|---|
| BF16 (default) | 0.16 / 0.66 | 9e-5 | 0 |
| FP8, all seven projections | 0.75 / 2.30 | 6e-4 | 0 |
| FP8, attention projections only | 0.37 / 1.28 | 4e-4 | 0 |
| FP8 without `down_proj` | 0.55 / 2.57 | 1.4e-3 | 0 |
| FP8 with activation scales times 0.3 | 1.12 / 4.21 | 4.0e-3 | 0 |
| FP8 with activation scales times 0.1 | 5.40 / 16.7 | 1.7e-3 | 0 |

No non-finite score. The vision tower takes 77% to 80% of a request and runs once per
image, so the faster decoder changes the request time by 4% to 5% only. The E2E case
has one image with very safe scores (log-odds -20 to -39). On it the FP8 log-odds
error is 0.90 (BF16 0.52), and builds with the activation scales times 0.3 or 0.5 give
0.57 and 1.15: the case cannot catch under-scaled activations, so an FP8 build could
regress without a test failure. NVFP4 was not tried.
