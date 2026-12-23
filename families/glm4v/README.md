# GLM-4.1V

This family targets `zai-org/GLM-4.1V-9B-Thinking` at revision
`3c1471e51dc811b589d4d12b1c1c7c1c941267c2` in bf16 (default) or FP32 using
Transformers 5.3.0.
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
are rejected. bf16 builds use the BF16 checkpoint tensors as stored; FP32 builds
(`--precision fp32`) convert them exactly to FP32.

Tests compare small upstream vision and text stages at `5e-5` absolute and
relative tolerance, including bicubic positions and shifted image blocks.
Real checkpoint tests compare complete vision features at `0.003` absolute /
`0.001` relative tolerance and require exact greedy IDs and text through the
native Task and CLI. The bf16 case (`manifests/glm4.1v-9b-thinking-bf16.json`)
instead requires every native token to be within 1.0 of the FP32 model's largest
logit given the bundle's own earlier tokens, image-feature cosine of at least
0.998 and a teacher-forced KL divergence below 0.002 on the FP32 greedy tokens
(measured: logit gap 0, cosine 0.9997, KL 2.4e-4). Tokenizer, chat template,
three-axis positions, patch packing, repeated requests, and rejection recovery have independent checks. The benchmark uses the original synthetic checkerboard image and its instruction.

Build `trtmc`, `trtmc_backend_trt`, `trtmc_model_glm4v`, `glm4v_e2e`,
`glm4v_tokenizer`, and `glm4v_preprocess`. Run
`pytest families/glm4v/tests --e2e-model glm4v -q` with
`TRTMC_GLM4V_MODEL_DIR`, `TRTMC_RUNTIME_ROOT`, and `TRTMC_BINARY` configured.
Set `TRTMC_NATIVE_BUILD_DIR` to the matching CMake build tree configured
with `-DTRTMC_BUILD_TESTS=ON`. The test builds its native helper executables
there and loads runtime libraries from `TRTMC_RUNTIME_ROOT`.

## Precision

The default build runs both engines in bf16. The RMS and layer-norm statistics,
the attention scores, mask and Softmax, and every engine input and output stay
FP32, so the runtime and `runtime.json` are the same for both precisions. The
text engine has no KV cache: every generated token runs all 256 rows, so the
text step is a 256-row forward pass.

TensorRT 11.5, 224×224 image, 256-token profile, GPU time; a request is the
vision engine plus 16 text steps:

| GPU | Vision FP32 / bf16 | Text step FP32 / bf16 | Request FP32 / bf16 | Plans FP32 / bf16 |
|---|---|---|---|---|
| B200 | 10.69 / 1.61 ms | 90.87 / 7.09 ms (12.8x) | 1465 / 115 ms (12.7x) | 38.3 / 19.2 GiB |
| B300 | 9.67 / 1.41 ms | 84.16 / 6.24 ms (13.5x) | 1356 / 101 ms (13.4x) | 38.3 / 19.2 GiB |

Against the FP32 Transformers model on 24 held-out COCO image requests (32
greedy tokens each, teacher forced, 768 positions), the bf16 build has a mean
KL divergence of 4.5e-4 (B200) / 5.1e-4 (B300) and 98.7% / 99.2% top-1
agreement; the first 16 free-running greedy tokens equal the FP32 model's in
23 / 24 (B200) and 24 / 24 (B300) requests; image-feature cosine is at least
0.9989; no logit is non-finite. The FP32 build keeps KL 6e-7 and 100% top-1
agreement.
