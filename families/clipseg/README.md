# CLIPSeg

The public `image_text_to_foreground_probability_map` v1.0 Task accepts one packed RGB image and a text prompt. Its owned result contains the full row-major foreground-probability matrix on the model’s native output grid. Byte RGB and normalized float32 RGB inputs are supported. Rebuild legacy `text_prompted_segmentation` bundles for this Task.

The native image processor resizes the complete RGB image directly to the
checkpoint's square input. It preserves Pillow's integer coefficient and byte
rounding rules. Resize workspace uses one source row, four filtered rows,
axis coefficient tables and the fixed output; it does not allocate a
source-height by output-width intermediate image. Invalid image metadata and
preprocessing errors are rejected before either engine runs.

Applications accepting untrusted inputs should enforce prompt byte and image
pixel admission limits before calling the task. Tokenization and resizing still
take work proportional to the admitted input, and the encoded-token profile
limit is a separate compatibility check after tokenization.

Native Unicode tokenization requires ICU `uc` development libraries. Explicit
selection with `-DTRTMC_BUILD_FAMILIES=clipseg` fails at configuration time when
ICU is absent. Default builds may skip the optional family; explicitly building
`trtmc_model_clipseg` then reports the missing prerequisite.

Reference preprocessing requires Pillow 13.x bilinear filtering (resample=2).
Native resizing follows its
shape-dependent pass order, including vertical-first filtering for strongly
anisotropic downsampling, with byte rounding between passes. The native tests
include independent Pillow 13 pixel goldens and a tall-image allocation bound.

Concurrent calls on one loaded pipeline serialize tokenization, both engines
and the final mask copy. Separately loaded pipelines keep independent locks.

## Precision

Both engines build in fp16 by default; `--precision fp32` builds the previous
fp32 engines (TF32 off). In fp16 the layer norms take their statistics in
fp32, the conditional embedding crosses between the engines in fp32 and the
mask probabilities leave the engine in fp32. Batch 1, TensorRT 11.4, both
engines together (352 x 352 input):

| GPU | fp32 ms | fp16 ms | fp16 vs fp32 | bundle MiB fp32 / fp16 |
|---|---|---|---|---|
| B200 | 4.223 | 0.900 | 4.7x | 523.9 / 265.2 |
| B300 | 4.009 | 0.849 | 4.7x | 523.8 / 265.2 |

Against PyTorch fp32 on 356 held-out COCO image / class-prompt pairs
(validation images 2000 to 2199, prompts `a <class>` for up to two classes
present in each image), the p > 0.5 masks of the fp16 engine have a mean IoU
of 0.992 to 0.993 (fp32 engine: 0.9999) and a mean absolute probability error
of 0.0003; no non-finite output on noise, black and white images and long
prompts.

## FP8 quantization study (not shipped)

FP8 self-quantization of the CLIP encoder projections (q/k/v/`out_proj`,
`fc1`, `fc2`; per-tensor weight scale amax / 448, static activation scales
from ModelOpt `FP8_DEFAULT_CFG` max calibration on 200 COCO validation images
with four class prompts each) was built and measured on TensorRT 11.4 against
the fp16 default. It is not shipped: every recipe that gives a size gain moves
the masks far from the original model, while the speed gain is at most 1.07x.
This section records the numbers so the study does not have to be repeated;
the FP8 code is not in the family.

| Recipe (FP8 projections) | IoU vs PyTorch, mean / 5th percentile | mean abs prob error | FP8 vs fp16 (B300) | bundle MiB |
|---|---|---|---|---|
| none (fp16 default) | 0.992 / 0.973 | 0.0003 | 1.00x | 265 |
| text tower only | 0.933 / 0.59 | 0.0030 | 1.03x | 232 |
| image-tower `fc1` only | 0.924 / 0.66 | 0.0031 | 1.01x | 243 |
| MLPs of both towers | 0.913 / 0.61 | 0.0043 | 1.03x | 199 |
| image tower only | 0.898 / 0.49 | 0.0047 | 1.03x | 199 |
| all, layer 0 and text layer 11 fp16 | 0.901 / 0.41 | 0.0046 | 1.06x | 178 |
| all (B200: 1.07x) | 0.895 / 0.42 | 0.0052 | - | 166 |

IoU of the p > 0.5 masks on the held-out pairs of the precision section. The
decoder reads hidden states of image-tower layers 3, 6 and 9 without a norm,
and the masks are thresholded at 0.5, so small errors move mask borders: even
the text tower alone (it reaches the decoder only through FiLM) loses 6 points
of IoU. No non-finite output in any recipe.

### NVFP4

Not built: FP8 already moves the masks too far, and the engines are short at
batch 1 (0.3 and 0.5 ms).
