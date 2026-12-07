# CLIPSeg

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
