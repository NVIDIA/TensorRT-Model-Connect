# ERNIE 4.5 VL Mixture of Experts

This family builds the original
[baidu/ERNIE-4.5-VL-28B-A3B-Thinking](https://huggingface.co/baidu/ERNIE-4.5-VL-28B-A3B-Thinking)
layout for the `images_text_to_text` and `video_text_to_text` Tasks.

The TensorRT profile uses unquantized BF16 on one GPU. It keeps both expert banks
in the decoder plans and the input embedding table on the host. The default
context budget is 4,096 tokens, including media and generated tokens. The
processor limits each frame to 4,096 vision patches.

The runtime accepts one user turn and an optional text-only system message.
Image parts accept contiguous RGB, RGBA or grayscale pixels. Video parts accept
predecoded frames in presentation order, with at most 32 input frames per part.
The temporal resampler pairs adjacent frames and repeats the final frame for an
odd count. Generation is greedy. `max_new_tokens` defaults to 128 and
`thinking_mode` defaults to true.

Each decoder layer picks its six routed experts with one dynamic slice per expert from
the resident BF16 expert stacks and runs their matmuls in BF16 with FP32 accumulation,
as Transformers does. With TensorRT 11.5 and the default 4,096-token context, one decode
step takes 7.7 ms on B200 and 7.6 ms on B300 (10.0 and 9.6 ms when the experts were
gathered and multiplied in FP32), with the same teacher-forced KL against Transformers
BF16 (0.0009).

The native CLI accepts repeatable PNG or JPEG frames in presentation order.

```sh
trtmc ernie4_5_vl_moe video-to-text model.bundle --frame frame-0.png --frame frame-1.png --prompt "What moves?"
```

The family tests use the pinned checkpoint manifests and compare generated
token IDs with the Transformers reference. The evidence report keeps the OCR
image and the ordered frame files passed to the video CLI. The FP8 case checks the
OCR answer and teacher-forced scores against Transformers BF16 on the OCR prompt and
five text prompts.

## Quantization

`quantization="fp8"` quantizes the routed text experts of the original BF16 checkpoint at
build time; everything else runs as in the default BF16 build. The default stays
unquantized.

```python
BuildRequest(
    model_dir=...,
    output_path="ernie-vl-fp8.bundle",
    family="ernie4_5_vl_moe",
    task="images_text_to_text",
    precision="bf16",
    quantization="fp8",
)
```

Recipe (W8A8, static per-tensor scales):

- No FP8 or NVFP4 checkpoint of ERNIE-4.5-VL-28B-A3B-Thinking is published, so the
  weights are quantized from the BF16 checkpoint.
- Quantized: the fused gate/up and the down projection of the 64 routed text experts of
  layers 1 to 27. One weight scale per layer and projection, `max(abs(w)) / 448`.
  Activation scales `amax / 448` were calibrated once with `calibrate_fp8_scales.py`
  (BF16 model in Transformers, 512 cnn_dailymail chat samples of up to 512 and 1024
  tokens, the largest input any text expert saw per layer) and are stored in
  `fp8_activation_scales.json`. A down input above 20 times the median stays BF16 (none:
  the largest, layer 27, is 19 times the median).
- Not quantized: the vision experts (text calibration does not reach them), the shared
  experts, the dense MLP of layer 0, attention, the routers, the vision encoder and
  resampler, the embedding, `lm_head` and the norms.
- Graph: the six selected experts are picked with the same dynamic slices as in the BF16
  engine, from a constant of FP8 grid values, then `Quantize(1.0)` and
  `Dequantize(scale)`; TensorRT stores the text experts as FP8 and runs their matmuls as
  FP8 GEMMs with BF16 outputs.

Results against the default BF16 build, TensorRT 11.5, default 4,096-token context, one
decode step (28 decoder layers and the head), both builds in the same job:

| GPU | Decode BF16 / FP8 | Decoder plans BF16 / FP8 |
|---|---|---|
| B200 | 7.68 / 7.30 ms (1.05x) | 54.3 / 35.8 GiB |
| B300 | 7.58 / 7.30 ms (1.04x) | 54.3 / 35.8 GiB |

Teacher-forced against Transformers BF16 (24 text prompts with 64 generated tokens, 1,489
steps; 12 image prompts with 48 tokens, 513 steps), no non-finite value:

| Engine | Text KL / top-1 | Image KL / top-1 |
|---|---|---|
| BF16 (default) | 0.0009 / 99.1 % | 0.0010 / 99.0 % |
| FP8 | 0.0030 / 98.5 % | 0.0028 / 98.4 % |

The FP8 E2E case bounds the teacher-forced KL at 0.0055 over the OCR prompt and five text
prompts (FP8: 0.0038; activation scales x0.3: 0.0076, x0.1 fails as well).

The FP8 gain is small because each decode step also runs attention over the full
4,096-row cache, the shared experts and the vision expert bank, which stay BF16.

NVFP4 is not added: NVFP4 weights alone (block 16, BF16 activations, a lower bound for the
NVFP4 loss) already give KL 0.012 on the text prompts, 4.2 times the FP8 KL.
