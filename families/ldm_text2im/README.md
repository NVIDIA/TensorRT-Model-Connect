# BERT-conditioned latent diffusion

This family owns `CompVis/ldm-text2im-large-256` through the `text_to_image`
Task. It builds three FP32 TensorRT engines for the checkpoint's LDMBert
encoder, conditional UNet, and VAE decoder. Build-time ONNX export describes
those computation graphs; the native runtime executes the TensorRT plans.

The native pipeline tokenizes with the checkpoint's WordPiece vocabulary,
pads or truncates to 77 tokens, performs deterministic DDIM sampling with
optional classifier-free guidance, and decodes a 256 × 256 RGB image.
Guidance scale one disables the unconditional pass. Other nonnegative scales
use the publisher's guided combination, including scale zero. The Task
declares `num_steps`, `guidance_scale`, and `seed`; an initial-latent replay
buffer allows exact comparison with another runtime's sampler.

The initial profile uses one image on one GPU. The image grid, token context,
FP32 precision, and deterministic scheduler are validated before compilation.
The default request uses 50 steps and guidance scale one. The direct E2E
cases validate two-step guided and unguided paths against the pinned Diffusers
pipeline with identical initial latents, checking image shape, finite pixels,
PSNR, and mean absolute error. Native tests check DDIM spacing and updates.

Build `trtmc`, `trtmc_backend_trt`, `trtmc_model_ldm_text2im`, and
`test_ldm_text2im_scheduler`. After caching the manifest's exact checkpoint:

```bash
PYTHONPATH=core/builder:apps/benchmark:. \
TRTMC_BINARY=/path/to/build/trtmc \
TRTMC_RUNTIME_ROOT=/path/to/build \
python3 -m pytest families/ldm_text2im/tests --e2e-model ldm_text2im -q
```
