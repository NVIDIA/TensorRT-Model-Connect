# FLUX

The FLUX family generates RGB images from text with FLUX.1-schnell, FLUX.2-dev
and the FLUX.2 Klein base checkpoint. New single-image bundles use
`text_to_image`. A FLUX.1 build with a native batch profile and `max_batch_size > 1` uses
`batch_text_to_image` and also supports single-image requests. FLUX.2 builds a fixed single-image denoiser. Older FLUX.2 bundles that recorded a
larger batch envelope still execute single-image requests. The original
`image_generation` and `image_generation_batch` build selectors remain available.

Load a bundle with the C11 or C++17 SDK to discover the version 1.0 Tasks and
their configuration fields. The public Tasks accept up to 10,000 denoising steps,
including when using the bundle’s default schedule. The output width and height are fixed by the
bundle. On a legacy `image_generation` bundle, zero for either dimension selects its built size.
Set `num_steps`, `seed` or `guidance_scale` per request. A negative
seed selects the original default of 42. The Klein base checkpoint accepts
`negative_prompt` for true classifier-free guidance. Each public prompt and
negative prompt can contain up to 1 MiB of UTF-8. The model’s tokenizer retains
its existing sequence handling.

The optional float32 initial latent array uses the same channel-major layout
as `trtmc generate-image --initial-latents-raw`. Supply the complete tensor
for a single image or omit it to use the family RNG. A native batch takes
ordered prompts and unsigned per-item seeds. Items share the diffusion
schedule and guidance settings. The family chunks larger requests to its
built batch capacity. The output for each item owns its normalized HWC RGB
pixels. With tensor or context parallelism, rank zero returns the pixels and
the other ranks signal completion.

## Large plans in single-device FLUX.2 bundles

For a single-device FLUX.2 `text_to_image` build, the family stages large
serialized TensorRT plans in 64 MiB parts. Publishing a split plan requires
up to one additional part of disk space during the copy. A plan that would
need more than 4,096 parts (over 256 GiB) uses one ordinary section. Compiler
temporary files and other single-section assets retain their own storage
requirements. The FLUX runtime assembles the parts in order and passes the
complete serialized plan to TensorRT.

A bundle with split plans requires the matching FLUX runtime. Existing
single-section bundles continue to load. Use the explicit `image_generation`
build selector when exporting for a runtime or inspection tool that expects
each complete plan in one named section. Tools inspecting a new split bundle
can read the logical plan lengths and part size from `plan_chunks_v1` in
`runtime.json`. For each declared plan, concatenate `<plan>.part.0`,
`<plan>.part.1` and the remaining numbered sections in numeric order.
