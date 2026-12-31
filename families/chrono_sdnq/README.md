# ChronoEdit SDNQ

This family owns `Disty0/ChronoEdit-14B-SDNQ-uint4-svd-r32` at revision
`2edaa00fe74ea861ca1e272e921105a72afb00cd`. The Task is
`images_text_to_image_edit`: pass one contiguous uint8 RGB 224×224 source and
an editing instruction. The owned float RGB output is the final image from
the original five-frame edit path. Temporal reasoning and other frame counts,
image sizes, batches, and parallel configurations are unsupported.

Build with FP32 precision. The family reads the published group-128 UINT4
weights, affine scales and offsets, and rank-32 residuals, and reconstructs
ordinary FP32 matrices. It loads every required checkpoint parameter strictly.
The complete UMT5, CLIP vision, causal Wan VAE, and 40-layer ChronoEdit
transformer execute through five strongly typed TensorRT engines. Padding
features, first-frame masks, two-frame latent positions, and VAE normalization
follow the original pipeline.

Configuration accepts `num_steps` (1–1000, default 50, with a unique initial
timestep), `guidance_scale`
(nonnegative, default 2.5), and `seed` (uint32, default zero). Guidance above one
uses the empty negative prompt. A portable SplitMix64/Box–Muller stream supplies
initial noise. Optional replay requires finite NCTHW float values of shape
`[1,16,2,28,28]`. Instructions support printable ASCII and whitespace, excluding
HTML entities and tokenizer control syntax, and are limited to 16,384 bytes.

The full SDK tests compare the final edited image with the unmodified
Diffusers/SDNQ pipeline, generating all five reference frames. Gates are maximum
pixel error 0.002, mean absolute error 0.001, and PSNR at least 45 dB. Set
`TRTMC_CHRONO_SDNQ_MODEL_DIR` to the checkpoint directory and
`TRTMC_RUNTIME_ROOT` to the directory containing the runtime libraries. Configure
CMake with `-DTRTMC_BUILD_TESTS=ON`, build `test_chrono_sdnq_sdk_cpp`, and set
`TRTMC_NATIVE_BUILD_DIR` to that CMake build directory. The SDK target also
builds `test_chrono_sdnq_scheduler` for the independent scheduler comparison.
Install `tests/requirements.txt` in a separate reference environment
and set `TRTMC_CHRONO_SDNQ_REFERENCE_PYTHON` to its interpreter. The pinned
Transformers version preserves the published shared UMT5 embedding; the oracle
verifies the loaded table against the checkpoint before inference.

## FP8 quantization (not shipped)

`--quantization` accepts only `none`, and FP8 was not measured. The checkpoint
is already quantized: the 40-layer transformer and the UMT5 text encoder are
stored as SDNQ UINT4 weights with rank-32 SVD residuals, and the family
reconstructs FP32 matrices from them so that the output matches the
Diffusers/SDNQ pipeline (PSNR at least 45 dB). FP8 would round these
reconstructed weights a second time and round the activations as well,
stacking a new error on top of the 4-bit one, and it would make the engine
differ from the reference that the published checkpoint defines. No FP8 or
NVFP4 export of ChronoEdit is published.

The family builds FP32 only, so a 16-bit build is the first step to a faster
engine. A lower-bit path that fits this checkpoint would read the published
4-bit weights and low-rank residuals directly, instead of re-quantizing them
to FP8.
