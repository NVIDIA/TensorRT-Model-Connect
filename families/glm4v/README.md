# GLM-4.1V

This family targets `zai-org/GLM-4.1V-9B-Thinking` at revision
`3c1471e51dc811b589d4d12b1c1c7c1c941267c2` in FP32 using Transformers 5.3.0.
The public C11 and C++17 `images_text_to_text` v1.0 Task accepts one 224×224 RGB image and generates
greedy text within a 256-token capacity. `use_chat_template=true` applies the
published single-user image conversation and optional system prompt; raw
prompt continuation is also available. Images and video placeholders in the
text are rejected because the family inserts the one-image prefix itself. Pass one user message containing the image followed by text. RGB storage may be packed uint8 or float32 in [0,1]. A separate system text message enables the chat template, or supply the original system-prompt configuration with chat mode enabled. The image is required in raw and chat modes. Existing `vision_language_generation` bundles remain loadable. Returned results own the generated IDs and decoded text after the model is released.

The checkpoint template requires `enable_thinking=true`.
The Task declares `fixed_image_height` and `fixed_image_width` as 224. The
native SDK worker can use them to check the image header before decoding.
The instruction and optional system prompt share a 256 KiB UTF-8 limit
before formatting. The 256-token context still applies.

The family owns the temporal patch projection, learned bicubic position
sampling, two-axis vision rotary attention, patch downsampling, gated image
adapter, and GLM text decoder. Text attention uses mixed three-axis positions,
interleaved partial rotary dimensions, grouped KV heads, four normalization
boundaries per block, and the packed gate/up projection. Native orchestration
owns the effective byte-level BPE, chat formatting, image positions, greedy
selection, and all four checkpoint EOS IDs. TensorRT executes all neural math.

The first profile uses the processor's unchanged 224×224 geometry, normalization,
2×2 spatial grouping, and duplicated temporal samples. Other image dimensions,
video, sampling, quantization, mixed precision, sharding, and dynamic KV caches
are rejected. BF16 checkpoint tensors are converted exactly to FP32 at build.

Tests compare small upstream vision and text stages at `5e-5` absolute and
relative tolerance, including bicubic positions and shifted image blocks.
Real checkpoint tests compare complete vision features at `0.003` absolute /
`0.001` relative tolerance and require exact greedy IDs and text through the
native Task and CLI. Tokenizer, chat template, three-axis positions, patch
packing, repeated requests, and rejection recovery have independent checks. The benchmark uses the original synthetic checkerboard image and its instruction.

Build `trtmc`, `trtmc_backend_trt`, `trtmc_model_glm4v`, `glm4v_e2e`,
`glm4v_tokenizer`, and `glm4v_preprocess`. Run
`pytest families/glm4v/tests --e2e-model glm4v -q` with
`TRTMC_GLM4V_MODEL_DIR`, `TRTMC_RUNTIME_ROOT`, and `TRTMC_BINARY` configured.
Set `TRTMC_NATIVE_BUILD_DIR` to the matching CMake build tree configured
with `-DTRTMC_BUILD_TESTS=ON`. The test builds its native helper executables
there and loads runtime libraries from `TRTMC_RUNTIME_ROOT`.
