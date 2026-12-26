# SAM-HQ image encoder features

This family builds the image path of `syscv-community/sam-hq-vit-base` at
revision `f906a2e3f60fda2f12eb717cef18614f66c43124` for
`image_to_spatial_features`, batch one, and one GPU.
It implements all 12 vision blocks, padded local windows, global attention,
learned absolute and decomposed relative positions, exact GELU MLPs,
and the complete convolution/normalization neck. It returns
`image_embeddings` (`256 x 64 x 64`) and `early_features` (`768 x 64 x 64`),
the first global block's intermediate used by the HQ decoder. Both maps
have stride 16 in processed-image coordinates.

The native Task accepts square float32 RGB HWC images in `[0,1]`.
It quantizes source pixels to uint8, resizes with Pillow bilinear filtering
to 1024, and applies ImageNet normalization. For square images the official
processor needs no effective padding. The returned transform maps source
image edges onto this 1024 grid. Non-square images, point/box prompts,
mask decoding, bf16 and quantization are outside this image-feature slice.

## Precision

The default precision is fp16: the 12 vision blocks and the convolution neck
run in fp16, while the patch embedding, the absolute positions, the layer-norm
statistics and the engine I/O stay float32 (an fp16 patch embedding moved the
features about twice as far from the reference). `--precision fp32` builds the
checkpoint's own float32 engine (TF32 off).

| GPU, TensorRT 11.5 | fp32 | fp16 | speedup |
|---|---|---|---|
| B200 | 25.8 ms | 5.20 ms | 5.0x |
| B300 | 24.8 ms | 5.41 ms | 4.6x |

One 1024 x 1024 image, engine time only; the plan is 186 to 187 MiB against
354 MiB. On 64 COCO validation images the fp16 maps differ from the
Transformers float32 reference by 0.2 % (`image_embeddings`) and 0.3 to 0.4 %
(`early_features`) relative L2 error, and masks decoded from them by the
Transformers HQ mask decoder (four random point prompts per image) reach a mean IoU of 0.992 to
0.993 against masks decoded from the reference maps (fp32 engine: 0.99997).

## Tests

The direct test compares both maps for two source image sizes to the
independent Transformers 5.2 `SamHQModel.vision_encoder` and complete
published processor: the fp32 case at `atol=0.001`, `rtol=0.0001`, the fp16
case by relative L2 error and cosine (`max_relative_error`, `min_cosine` in
its manifest). CPU tests independently compare preprocessing for upsampling,
downsampling, and unchanged size.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/sam_hq/tests --e2e-model sam_hq -q
```

Set `TRTMC_SAM_HQ_MODEL_DIR` to the pinned checkpoint directory,
`TRTMC_BINARY` to `trtmc`, and `TRTMC_RUNTIME_ROOT` to the native build directory.
