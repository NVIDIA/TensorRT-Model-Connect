# CIFAR-10 DDPM image generation

Supports `google/ddpm-cifar10-32` (`DDPMPipeline`, unconditional `UNet2DModel`) through
`image_generation`. The bundle holds one UNet engine and the fixed-large DDPM schedule; the
native runtime owns the noise stream, the scheduler steps and the image layout. One 32x32 RGB
image per request; `num_steps` defaults to the 1000 training steps.

## Precision

fp16 is the default: a request is 2.7x (B300) to 3.8x (B200) faster than with FP32, and the
images match the FP32 pipeline up to fp16 rounding. `--precision fp32` builds the previous FP32
engine (TF32 disabled). Both engines take and return FP32 tensors. The fp16 engine runs the
convolutions, the attention and the time embedding in fp16; the GroupNorm mean and variance stay
FP32 (fp16 statistics were 1.35x slower on B200 for the same image error).

TensorRT 11.5, one image, medians of 5 interleaved rounds. "Request" is the whole sampling loop
as the runtime runs it: per step, copy the sample in, run the UNet, copy the noise out and run
the scheduler step on the host (timed from Python). Image error against the Diffusers FP32
pipeline with the same noise on 16 held-out seeds at 20 steps and 2 at 1000 steps, pixels in
[0, 1]:

| Item | FP32 | fp16 (default) |
|---|---|---|
| UNet call, B200 / B300 | 3.48 / 3.30 ms | 0.73 / 0.88 ms |
| Request, 20 steps, B200 / B300 | 74.0 / 73.8 ms | 19.6 / 26.7 ms |
| Request, 1000 steps, B200 / B300 | 3.70 / 3.63 s | 0.97 / 1.34 s |
| Plan size | 205 MiB | 71 MiB |
| Image RMSE, 20 steps, mean / worst seed (B200) | 1e-6 / 4e-6 | 4.0e-4 / 6.8e-4 |
| Largest pixel error, 20 / 1000 steps (B200) | 1e-5 / 7e-5 | 0.005 / 0.010 |
| Non-finite values | 0 | 0 |

The fp16 E2E case (`ddpm-cifar10-fp16-fixed-large`) bounds the denoiser error at 0.05, the image
RMSE at 0.004 and the largest pixel error at 0.03; measured 0.003 / 3e-4 / 0.001 on B200 and a
denoiser error of 0.021 on B300. The FP32 case keeps its bounds.
