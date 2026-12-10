# Shap-E

[OpenAI Shap-E](https://huggingface.co/openai/shap-e) generates a textured
triangle mesh from a text prompt. The `text_to_mesh` Task builds a TensorRT
bundle for the checkpoint's CLIP text encoder, diffusion prior, parameter
projection and signed-distance and color field. The family runs an eight-step
Heun schedule and returns the extracted 3D surface with linear RGB vertex colors.

Build from a local checkpoint with the FP32 TensorRT profile. Run the Task with
a prompt and optional `seed` in the unsigned 32-bit range and
`guidance_scale` between 1 and 16. The default seed is 0 and guidance is 4.
The seeded latent uses MT19937 and Box–Muller for reproducible input replay.

The E2E testcase compares geometry, triangle count, surface area and vertex
colors against the official Diffusers pipeline using the same initial latent.
