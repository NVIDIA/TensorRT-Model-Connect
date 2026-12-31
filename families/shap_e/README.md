# Shap-E

[OpenAI Shap-E](https://huggingface.co/openai/shap-e) generates a textured
triangle mesh from a text prompt. The `text_to_mesh` Task builds a TensorRT
bundle for the checkpoint's CLIP text encoder, diffusion prior, parameter
projection and signed-distance and color field. The family runs an eight-step
Heun schedule and returns the extracted 3D surface with linear RGB vertex colors.

Build from a local checkpoint; the default profile is fp16 and `--precision fp32`
builds FP32 engines. Run the Task with
a prompt and optional `seed` in the unsigned 32-bit range and
`guidance_scale` between 1 and 16. The default seed is 0 and guidance is 4.
The seeded latent uses MT19937 and Box–Muller for reproducible input replay.

The E2E testcases (one FP32 and one fp16 build) compare geometry, triangle count,
surface area and vertex colors against the official Diffusers FP32 pipeline using the
same initial latent.

## fp16 default

The fp16 build runs the diffusion prior, the parameter projection and the signed
distance and color field in fp16. The CLIP text encoder (one call per request) and the
field's positional encoding (it scales positions by up to 2^14) stay FP32. Every
engine takes and returns FP32 tensors, so the native runtime is the same for both
precisions.

Speed, TensorRT 11.5, GPU time of one request = text encoder + 15 prior calls (eight
Heun steps, both guidance halves in one call) + parameter projection + 130 field calls
(128 for the 128^3 grid, about 2 for the vertex colors). Each engine is timed alone,
median of 100 launches; the CPU marching cubes is the same in both builds. The B300
numbers are from a PCIe B300 board.

| GPU | Precision | Prior call | Request (GPU) | Bundle |
|---|---|---|---|---|
| B200 | FP32 | 35.60 ms | 581.5 ms | 2.49 GiB |
| B200 | fp16 | 2.27 ms | 48.3 ms (12.0x) | 1.48 GiB |
| B300 | FP32 | 59.77 ms | 974.0 ms | 2.49 GiB |
| B300 | fp16 | 4.13 ms | 77.9 ms (12.5x) | 1.48 GiB |

Quality against the Diffusers FP32 pipeline (same initial latent, eight steps,
guidance 4) on 12 held-out prompts, mean over prompts (worst prompt in brackets);
distances are in the [-1, 1] mesh box, one grid cell is 0.016:

| Build | Mean vertex distance | Max vertex distance | Color error | Surface area error | Face count error |
|---|---|---|---|---|---|
| FP32 engine, B200 and B300 (8 prompts) | 7e-7 (1.2e-6) | 0.0002 to 0.0003 (0.0008) | 1.5e-6 (2.6e-6) | 1.4e-6 (5.4e-6) | 0 (0.004%) |
| fp16, B200 | 0.0009 (0.0014) | 0.040 (0.178) | 0.0012 (0.0046) | 0.22% (1.0%) | 0.27% (1.1%) |
| fp16, B300 | 0.0010 (0.0016) | 0.024 (0.063) | 0.0014 (0.0065) | 0.12% (0.42%) | 0.14% (0.37%) |
| Diffusers fp16 pipeline, B200 and B300 (8 prompts, floor) | 0.0006 (0.0009) | 0.024 to 0.046 (0.18) | 0.0010 (0.0030) | 0.09% (0.24%) | 0.09% to 0.15% (0.28%) |

No output was non-finite. The large maximum vertex distances come from thin parts
(a cactus spine, a duck's beak) that move by a few cells in both the fp16 engine and
the Diffusers fp16 pipeline.

The guided eight-step trajectory amplifies small differences. The TensorRT fp16 prior
differs from FP32 by 0.29% to 0.31% per call (relative L2), about twice the Diffusers
fp16 prior (0.13% to 0.14%), mostly from the fp16 feed-forward output projection
(K = 4096). On B200 this was enough for one held-out prompt ("a white coffee mug",
seed 99) to converge to a different mug (surface area +17%) in most fp16 builds; the
B300 builds and the Diffusers fp16 pipeline kept its shape. Build with
`--precision fp32` when a mesh must match the FP32 pipeline closely.
