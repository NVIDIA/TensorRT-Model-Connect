# ERNIE Image

The FP32 profile targets `akshan-main/tiny-ernie-image-modular-pipe` at revision
`b55394c5a8a7f54b034db6e5ca253c3b62733e51`, using its unmodified
Diffusers 0.38.0 `ErnieImagePipeline` as the reference. It implements one 64×64
image per request, up to 128 GPT-2 tokens, classifier-free guidance, and the
checkpoint's FlowMatch Euler schedule. Prompt enhancement is absent from this
checkpoint. Image size and component topology are checked at build time.

Three family-owned TensorRT graphs implement the second-to-last GPT-2 hidden
state, joint ERNIE attention with partial three-axis rotary positions and shared
AdaLN conditioning, and the Flux2 VAE decoder. The decoder reverses packed
latent batch normalization using the pipeline's literal `1e-5` variance offset
and unpacks its 2×2 latent patches. Native orchestration owns byte-level BPE,
seeded CPU noise, guidance, Euler steps, and request validation. TensorRT owns
all GPU execution. There is no Python or Torch inference in the native runtime.

The published tiny checkpoint has a zero denoiser output head. Tests therefore
also compare a separate nonzero synthetic denoiser fixture against complete
upstream forwards. Component gates are `5e-5` absolute and relative; real
pipeline pixels use `2e-4` absolute and `1e-4` relative error. Native tests cover
multiple seeds, guidance, an empty prompt, repeat requests, rejection recovery,
tokenization, random inputs, and CLI PNG output.

Build `trtmc`, `trtmc_backend_trt`, the family DSO, and the
`ernie_image_e2e` / `ernie_image_inputs` targets, then run
`pytest families/ernie_image/tests --e2e-model ernie_image -q` with
`TRTMC_ERNIE_IMAGE_MODEL_DIR`, `TRTMC_RUNTIME_ROOT`, and `TRTMC_BINARY` configured.
Set `TRTMC_NATIVE_BUILD_DIR` to the configured CMake build tree when the runtime
libraries are installed in a separate directory.
FP16, quantization, sharding, dynamic KV caching, and other component profiles
are rejected.

## FP8 quantization (not shipped)

`--quantization` accepts only `none`, and FP8 was not measured. The supported
checkpoint is a tiny test pipeline (about 22,000 parameters, with a zero
denoiser output head): every GEMM is a few rows and columns wide, so the
engine time is launch overhead, and FP8 speed or quality numbers on this
checkpoint would say nothing about a full-size ERNIE Image model. No FP8 or
NVFP4 checkpoint of this pipeline is published. FP8 should be studied together
with support for a full-size checkpoint.
