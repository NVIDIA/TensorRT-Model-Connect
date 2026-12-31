# Pixtral from MLX checkpoints

`mlx-community/pixtral-12b-4bit` implements `images_text_to_text` with complete TensorRT vision, projection and causal language graphs. The builder decodes the fixed 64-element affine uint4 groups into FP16 weight constants. Activations use FP16 with explicit FP32 RMS reductions, rotary arithmetic for language attention, and attention probabilities. Vision feedforward follows the published MLX implementation's gated SiLU.

The profile accepts one user message containing one 512×512 UInt8 RGB image and one ASCII text part, in either order. Native execution owns the image normalization, prompt template, BPE, image token grid, feature injection, greedy generation and EOS handling. The formatted initial input is bounded to 1920 tokens; the graph supports 2048 positions and recomputes the prefix each step. Configure `max_new_tokens` from 1–128, default 128. Returned IDs include EOS when generated. Tools, additional messages/images, KV caching and engine quantization are unsupported.

Install `requirements.txt`, then build with `trtmc build CHECKPOINT --family pixtral_mlx --task images_text_to_text --precision fp16 --output model.bundle`. Use the public `ImagesTextToText` SDK Task for inference.

The checkpoint tests compare complete generated token IDs and text with
`tests/fixtures/reference.json` on two document fixtures, including both part
orders. The reference was recorded with the pinned checkpoint, MLX CUDA 0.32.4,
and MLX-VLM 0.7.12 on an ARM GH200. Each recorded result identifies the exact
prompt, fixture path and byte count, and generation limit. The published MLX CUDA wheels
lack kernels for the SM103 device in GB300 premerge.

Set `TRTMC_PIXTRAL_MLX_MODEL_DIR`, `TRTMC_BINARY`, and `TRTMC_RUNTIME_ROOT`, then
run `pytest families/pixtral_mlx/tests --e2e-model pixtral_mlx`. To replay the
independent oracle on a supported device, install `tests/requirements.txt` in a
separate interpreter and set `TRTMC_PIXTRAL_MLX_REFERENCE_PYTHON`.
`TRTMC_PIXTRAL_MLX_REFERENCE_LIBRARY_PATH` optionally selects that interpreter's
CUDA library search path. The live replay must match the recorded token IDs
and text.

## FP8 quantization (not shipped)

`--quantization` accepts only `none`, and FP8 was not measured. The checkpoint
is already quantized: every projection is stored as MLX affine UINT4 groups of
64 values (a scale and a bias per group). The builder decodes them into FP16
weight constants, and the E2E test requires the generated token IDs to match
the recorded MLX reference. FP8 would round these decoded weights a second
time (with one FP8 scale per tensor or per channel, the 16 levels of each
group are not FP8 values) and round the activations as well, stacking a new
error on top of the 4-bit one. No FP8 or NVFP4 export of this checkpoint is
published.

A lower-bit path that fits this checkpoint would read the published 4-bit
groups directly with a 4-bit weight-only GEMM, which keeps the published
weights exact and stores about a quarter of the FP16 weight bytes, instead of
re-quantizing them to FP8.
