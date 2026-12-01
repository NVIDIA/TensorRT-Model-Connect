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
