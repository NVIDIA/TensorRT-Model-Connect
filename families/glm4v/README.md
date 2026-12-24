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
video, sampling, NVFP4, mixed precision, sharding, and dynamic KV caches are
rejected. bf16 builds use the BF16 checkpoint tensors as stored; FP32 builds
(`--precision fp32`) convert them exactly to FP32.

Tests compare small upstream vision and text stages at `5e-5` absolute and
relative tolerance, including bicubic positions and shifted image blocks.
Real checkpoint tests compare complete vision features at `0.003` absolute /
`0.001` relative tolerance and require exact greedy IDs and text through the
native Task and CLI. The bf16 case (`manifests/glm4.1v-9b-thinking-bf16.json`)
instead requires every native token to be within 1.0 of the FP32 model's largest
logit given the bundle's own earlier tokens, image-feature cosine of at least
0.998 and a teacher-forced KL divergence below 0.002 on the FP32 greedy tokens
(measured: logit gap 0, cosine 0.9997, KL 2.4e-4). The FP8 case
(`manifests/glm4.1v-9b-thinking-fp8.json`) uses the same checks with bounds 2.0,
0.998 and 0.02 (see Quantization). Tokenizer, chat template,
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

## Quantization

```bash
PYTHONPATH=core/builder:. python3 -m tensorrt_model_connect build \
  zai-org/GLM-4.1V-9B-Thinking \
  --revision 3c1471e51dc811b589d4d12b1c1c7c1c941267c2 \
  --precision bf16 --quantization fp8 --output glm4v-fp8.bundle
```

No FP8 or NVFP4 checkpoint of GLM-4.1V-9B-Thinking exists (the published
quantized variants are AWQ, GPTQ and OpenVINO INT4), so `--quantization fp8`
quantizes the original BF16 checkpoint while it builds the text engine
(`quantization.py`); FP8 weights are never stored. The default stays `none`.
The recipe follows the VLM guidelines of ModelOpt (language model only, static
per-tensor scales, max calibration):

| Part | Precision |
|---|---|
| q, k, v, o, packed gate/up and down projections of the 40 text decoder layers | FP8 W8A8: weight scale `amax / 448`, static input scale |
| Layer 0 down projection (input scale more than 20 times the median of its kind) | bf16 |
| Vision encoder, image adapter, token embedding, language-model head, norms, attention products | bf16 (statistics and Softmax FP32) |

The input scales in `fp8_activation_scales.json` are the largest absolute
projection inputs (the ModelOpt `FP8_DEFAULT_CFG` max statistic) over 256 COCO
validation images with questions and teacher-forced reasoning text, each cut to
the 256-token profile, divided by 448 (`calibrate_scales.py`, a developer tool).
Another checkpoint or model config raises and asks for calibration. The
attention is explicit (FP32 scores, Softmax, matmul), so the FP8 Quantize in
front of the attention output projection builds on TensorRT 11.5. The
Dequantize writes bf16 like the unquantized GEMMs.

TensorRT 11.5, 256-token profile, GPU time (a request is the vision engine
plus 16 text steps):

| GPU | Text step bf16 / FP8 | Request bf16 / FP8 | Text plan bf16 / FP8 |
|---|---|---|---|
| B200 | 7.09 / 4.71 ms (1.51x) | 115.1 / 76.9 ms (1.50x) | 17.5 / 10.0 GiB |
| B300 | 6.24 / 4.60 ms (1.36x) | 101.3 / 74.9 ms (1.35x) | 17.5 / 10.0 GiB |

On the 24 held-out requests above, the FP8 build has a mean KL divergence of
0.0037 (B200) / 0.0033 (B300) from the FP32 Transformers model (bf16:
4.5e-4 / 5.1e-4) and 97.8% / 98.4% top-1 agreement (bf16: 98.7% / 99.2%); the
first 16 free-running greedy tokens equal the FP32 model's in 22 / 24 and 23 /
24 requests; no logit is non-finite. In the FP8 E2E case the largest greedy
logit gap is 0.31 and the teacher-forced KL 0.0045 (B200) / 0.0063 (B300);
activation scales times 0.3 (gap 3.2, KL 0.16) and 0.1 (gap 28, KL 3.0) fail it.

NVFP4 (block 16, `add_dynamic_quantize`, input scale = FP8 input scale / 6) was
measured and is not offered: with the packed gate/up and down projections in
NVFP4 and q, k, v, o in FP8, the text step is only 1.03x (B200, 4.55 ms) and
1.02x (B300, 4.49 ms) faster than FP8 (text plan 7.3 GiB) at 7.2x to 9x the
FP8 KL (0.027 / 0.030, top-1 96.0% / 95.6%). The 256-row text step is not bound
by weight reads, so 4-bit weights add little.
