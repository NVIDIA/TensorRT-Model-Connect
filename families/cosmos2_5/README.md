# Cosmos Transfer2.5 Edge video editing

The `cosmos2_5` family exposes `video_text_to_video_edit` for the
[nvidia/Cosmos-Transfer2.5-2B](https://huggingface.co/nvidia/Cosmos-Transfer2.5-2B)
Diffusers checkpoint and its Edge ControlNet. It derives Canny controls from
RGB video frames, edits them with a text prompt, and returns a clip with the
request's frame count, dimensions, and available timestamps.

## Build a bundle

The native runtime requires ICU and OpenCV core and imgproc development
packages. Install the Python build dependencies from `requirements.txt`. Use the
`diffusers/general` model revision and pre-stage the matching Edge ControlNet
and guardrail snapshots from the family test manifest in the Hugging Face
cache. These auxiliary files are resolved from the local cache during the
build. Access to the model and guardrail repositories may require accepting
their terms.

```bash
trtmc build nvidia/Cosmos-Transfer2.5-2B \
  --revision e81bab26e9b495d1778504f460519e2689306a0b \
  --task video_text_to_video_edit --precision bf16 \
  --video-num-frames 93 --image-height 704 --image-width 960 \
  -o cosmos-transfer25-edge.bundle
```

Set `--video-num-frames 9 --image-height 256 --image-width 448` for the
compact bundle. It resizes RGB frames to 704×960 before Canny, computes the
text conditioning and diffusion graph in FP32 from BF16 checkpoint weights,
and resizes the edited frames back to the request dimensions. The full
93-frame case uses BF16 diffusion and streams the Wan VAE across causal
chunks. Both paths run the packaged prompt and output-video safety checks.

The native entry point is `trtmc::VideoTextToVideoEdit` in
`<trtmc/video.hpp>`. Pass RGB frames matching the fixed bundle geometry.
The settings include the seed, denoising step count, guidance scale, and
optional negative prompt.

The qualification video is the robot clip linked in the [NVIDIA NIM quickstart](https://docs.nvidia.com/nim/cosmos/3.0.0/quickstart-guide.html). Both cases pin that public asset.

## FP8 quantization

`--quantization fp8` (93-frame BF16 profile only) quantizes the transformer and Edge
ControlNet projections listed in `quantization.RECIPE` at build time: attention `q`, `k`, `v`,
cross-attention `q` and both feed-forward projections of the 28 transformer and 4 ControlNet
blocks. Weights use a per-tensor `amax / 448` scale; activations use static per-tensor scales
from `fp8_activation_scales.json`, calibrated once by `calibrate_fp8_scales.py` on six public
clips. Other checkpoints are refused. The default stays `--quantization none`.

```bash
trtmc build nvidia/Cosmos-Transfer2.5-2B \
  --revision e81bab26e9b495d1778504f460519e2689306a0b \
  --task video_text_to_video_edit --precision bf16 --quantization fp8 \
  --video-num-frames 93 --image-height 704 --image-width 960 \
  -o cosmos-transfer25-edge-fp8.bundle
```

Measured with TensorRT 11.5 (one velocity evaluation at 93 × 704 × 960; four held-out clips,
36 steps, guidance 3, compared with the BF16 engine):

| | B200 BF16 | B200 FP8 | B300 BF16 | B300 FP8 |
|---|---|---|---|---|
| Velocity evaluation | 1348 ms | 1241 ms (1.09x) | 1705 ms | 1599 ms (1.07x) |
| Velocity plan | 5452 MiB | 3917 MiB | 5452 MiB | 3917 MiB |
| Mean LPIPS / mean PSNR vs BF16 | | | | 0.018 / 36.4 dB |

The FP8 E2E case reaches 36.0 dB minimum frame PSNR against Diffusers (B200). NVFP4 of the
feed-forward projections was 1-2% faster than FP8 but had about 3.5x the FP8 LPIPS, so it is
not offered.
