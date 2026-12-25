# BERT-conditioned latent diffusion

This family owns `CompVis/ldm-text2im-large-256` through the `text_to_image`
Task. It builds three TensorRT engines for the checkpoint's LDMBert
encoder, conditional UNet, and VAE decoder, in fp16 by default
(`--precision fp32` keeps FP32 engines). Build-time ONNX export describes
those computation graphs; the native runtime executes the TensorRT plans.

The native pipeline tokenizes with the checkpoint's WordPiece vocabulary,
pads or truncates to 77 tokens, performs deterministic DDIM sampling with
optional classifier-free guidance, and decodes a 256 × 256 RGB image.
Guidance scale one disables the unconditional pass. Other nonnegative scales
use the publisher's guided combination, including scale zero. The Task
declares `num_steps`, `guidance_scale`, and `seed`; an initial-latent replay
buffer allows exact comparison with another runtime's sampler.

The initial profile uses one image on one GPU. The image grid, token context,
precision, and deterministic scheduler are validated before compilation.
The default request uses 50 steps and guidance scale one. The direct E2E
cases validate two-step guided and unguided paths against the pinned Diffusers
pipeline with identical initial latents, checking image shape, finite pixels,
PSNR, and mean absolute error, for both the fp16 and the FP32 bundle. Native tests check DDIM spacing and updates.

Build `trtmc`, `trtmc_backend_trt`, `trtmc_model_ldm_text2im`, and
`test_ldm_text2im_scheduler`. After caching the manifest's exact checkpoint:

```bash
PYTHONPATH=core/builder:apps/benchmark:. \
TRTMC_BINARY=/path/to/build/trtmc \
TRTMC_RUNTIME_ROOT=/path/to/build \
python3 -m pytest families/ldm_text2im/tests --e2e-model ldm_text2im -q
```

## fp16 default

The three engines build in fp16; their inputs and outputs stay FP32, and the
UNet timestep stays FP32 (its sinusoidal embedding is computed in FP32). No
engine output was non-finite over 16 held-out Parti prompts at 50 steps,
with and without guidance, on B200 and B300.

TensorRT 11.5, batch 1, fp32 and fp16 plans built and timed in the same job
per GPU (median of CUDA-event timings); request = text encoder + 50 UNet calls
+ VAE decoder (guided: two text encoder and 100 UNet calls):

| GPU | UNet call fp32 | UNet call fp16 | Request fp32 | Request fp16 | Guided request fp32 | Guided request fp16 |
|---|---|---|---|---|---|---|
| B200 | 16.96 ms | 3.29 ms (5.2x) | 865.7 ms | 167.0 ms (5.2x) | 1720 ms | 332.7 ms (5.2x) |
| B300 | 16.17 ms | 3.07 ms (5.3x) | 825.8 ms | 156.3 ms (5.3x) | 1641 ms | 311.3 ms (5.3x) |

Plans: 6.77 GiB fp32, 2.76 GiB fp16 (text 1038, UNet 1688, decoder 98 MiB).

Quality against the Diffusers FP32 pipeline (same initial latents, 50 DDIM
steps, 16 held-out Parti prompts; mean / worst prompt; B200 first, B300 in
brackets):

| Guidance | Precision | PSNR | LPIPS (AlexNet) |
|---|---|---|---|
| 1 | FP32 | 100.8 / 79.9 dB (100.8 / 79.9) | 0.000 |
| 1 | fp16 | 53.4 / 35.5 dB (52.3 / 36.2) | 0.0004 / 0.0040 (0.0004 / 0.0036) |
| 6 | FP32 | 93.2 / 60.9 dB (93.3 / 60.9) | 0.000 |
| 6 | fp16 | 37.4 / 20.2 dB (37.4 / 20.2) | 0.011 / 0.077 (0.011 / 0.078) |

With guidance 6 the 50-step trajectory amplifies small differences: the same
fp16 bundle on B200 and on B300 differs by LPIPS 0.002 (worst 0.011). The
fp16 UNet error also depends on the kernels TensorRT picks at build time: over
eight fp16 builds the relative error of one UNet call against PyTorch FP32
(mean over 200 denoising calls) was 0.22% in five builds (the table above) and
0.09% to 0.10% in three, which reach 61 dB without guidance and 44 to 49 dB
with guidance 6. bf16 for the UNet was not better (guidance 1: 43.9 dB, LPIPS
0.0026).

The fp16 E2E cases (two DDIM steps) bound the PSNR against the Diffusers FP32
pipeline at 40 dB unguided and 32 dB guided (measured 45.5 to 55.2 dB and
36.8 to 50.7 dB on B200 and B300, depending on the fp16 kernels of the build)
and the mean absolute error at 0.006 and 0.02 (measured at most 0.0032 and
0.0099).

## FP8 quantization

`--quantization fp8` (with the default fp16 precision) quantizes the UNet at
build time; the text encoder and VAE decoder stay fp16. No FP8 or NVFP4
checkpoint of this model exists on the Hub, so the weights are self-quantized
from the original checkpoint: the weight scale is `amax / 448` per tensor, and
the static per-tensor activation scales come from
`fp8_activation_scales.json`, calibrated once with `calibrate_fp8_scales.py`
(max of the layer input over 128 Parti prompts x 50 DDIM steps, every other
prompt with guidance 6). The scale file also stores the weight maximum of each
quantized layer; a UNet with another config or other weights is refused.

```sh
trtmc build CompVis/ldm-text2im-large-256 -o ldm-fp8.bundle --quantization fp8
```

Recipe: the public ModelOpt / TensorRT UNet recipe, as in the
`stable_diffusion` and `lcm` families. Every Conv2d and Linear of the UNet is
FP8 (188 layers: resnet `conv1`, down/up-sampling convolutions, attention
`proj_in` / `proj_out`, `to_q` / `to_k` / `to_v`, GEGLU projection and
feed-forward output) except `conv_in`, `conv_out`, `conv_shortcut`, the second
convolution of each resnet (`conv2`), `time_emb_proj`, the time embedding and
the attention output projection `to_out.0`. The UNet is exported with ONNX
QuantizeLinear / DequantizeLinear pairs (opset 19, FP8 zero point); both
Dequantize layers output fp16.

TensorRT 11.5, batch 1, fp16 and FP8 plans built and timed in the same job per
GPU (median of 200 UNet launches, CUDA events); request = text encoder + 50
UNet calls + VAE decoder:

| GPU | UNet call fp16 | UNet call FP8 | 50-step request fp16 | 50-step request FP8 |
|---|---|---|---|---|
| B200 | 3.36 ms | 3.00 ms (1.12x) | 170.6 ms | 152.6 ms (1.12x) |
| B300 | 3.09 ms | 2.73 ms (1.13x) | 157.1 ms | 139.0 ms (1.13x) |

UNet plan: 1689 MiB fp16, 1125 MiB FP8 (-33%).

Quality: 16 held-out Parti prompts (not calibration prompts), fixed seeds, 50
DDIM steps, all three engines from TensorRT; mean / worst prompt, B200 first,
B300 in brackets. No engine output was non-finite.

| Guidance | LPIPS FP8 vs fp16 engine | PSNR vs Diffusers FP32, fp16 | PSNR vs Diffusers FP32, FP8 |
|---|---|---|---|
| 1 | 0.031 / 0.100 (0.030 / 0.094) | 53.5 dB (52.3) | 31.3 / 21.9 dB (31.5 / 22.5) |
| 6 | 0.079 / 0.219 (0.075 / 0.220) | 37.4 dB (38.3) | 23.7 / 15.6 dB (24.0 / 15.5) |

For reference, the same FP8 bundle on B200 and B300 differs by LPIPS 0.002
(guidance 1) and 0.024 (guidance 6), and one FP8 UNet call has a relative
error of 1.6% against PyTorch FP32 (fp16: 0.1% to 0.2%). Quantizing the
resnet `conv2` too is 4% faster but raises the LPIPS to 0.042 (guidance 1);
quantizing `to_out.0` builds on TensorRT 11.5 here but is slower and less
accurate; Linear layers only give 1.02x (B200) to 1.06x (B300).

The FP8 E2E cases (two DDIM steps, against the Diffusers FP32 pipeline) bound
the PSNR at 30 dB unguided and 23 dB guided (measured 36.6 to 37.1 dB and
28.8 to 29.9 dB on B200 and B300) and the mean absolute error at 0.02 and
0.05 (measured 0.0090 to 0.0093 and 0.023 to 0.027). With all activation
scales x0.3 the build gives 23.3 dB and 18.0 to 18.2 dB, with x0.1 21.1 dB and
15.1 dB, and fails both cases on both GPUs.
