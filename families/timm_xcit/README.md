# timm XCiT Task SDK

This family implements `IModel` and `IImageToClassScores`, with its own
`bind` declaration. Build/support/manifests use `image_to_class_scores`;
rebuild old `classification` bundles. There is no legacy alias or fallback.

The family preserves its graph, weights and image preprocessing. It returns
all host-owned logits in checkpoint class order, not probabilities or top-k.
Only explicit checkpoint `label_names` and `vocabulary_id` are published;
unknown metadata stays empty. No optional runtime Config fields are declared.

## Validate

```sh
cmake --build build --target test_timm_xcit_task_contract test_timm_xcit_image_preprocess
ctest --test-dir build --output-on-failure -R '^timm_xcit_(task_contract|image_preprocess)$'
python -m pytest families/timm_xcit/tests/test_e2e.py --e2e-testcase xcit-tiny-12-p16-224-fb-in1k -q
```

Use the existing E2E environment: native CLI, runtime libraries, cached checkpoint,
and `TRTMC_NATIVE_BUILD_DIR` pointing to the build directory. The Task contract
target also builds the C11 and C++17 SDK consumers. The original CLI/reference
oracle is retained; the two SDK consumers use the same decoded RGB pixels and
compare every score after releasing the model. Different JPEG decoders are not
claimed bitwise equivalent.

## Benchmark scope

The existing family-owned reference protocol retains the original entry ID,
workload, precision, 3 warmups, 10 measurements, 5% margin and top-class oracle.
Inference and complete host scores are timed; argmax, finite scans and JSON
reporting are not. The existing reference policy excludes preprocessing while
the native Task includes family preprocessing; this scope difference is not
claimed resolved and no performance improvement is claimed.

## FP8 quantization

`trtmc build ... --quantization fp8` (precision fp16) self-quantizes the original
checkpoint at build time; no FP8 checkpoint exists for the timm XCiT classifiers and no FP8
weights are stored. The default stays `none`. The block linears and the class-attention
key/value projections run as FP8 GEMMs: the weight gets one e4m3 scale per tensor
(`max(abs(weight)) / 448`) and the input a static per-tensor scale from
`fp8_activation_scales.json`, calibrated once with `calibrate_fp8_scales.py` (ModelOpt
`FP8_DEFAULT_CFG`, max calibration). Users do not run calibration. Seven model configs are
calibrated (nano, tiny, small, medium and large at patch 16, small_12 and large_24 at
patch 8, 224 px); another checkpoint or input size is refused with an error that names the
calibration tool, and an already quantized checkpoint is refused too.

FP8 runs at about the fp16 speed (0.99x to 1.03x); the gain is the plan size (20% to 31%
smaller for the manifest checkpoints).

| Choice | Decision |
|---|---|
| Quantized | per block: `attn.qkv` (one shared input scale, own weight scales), `attn.proj`, `mlp.fc1`, `mlp.fc2`; per class-attention block: `attn.kv` |
| fp16 | the patch-embedding convolutions, the position encoding, the depthwise convolutions of the local patch interaction, layer norms, the channel-attention and class-attention matmuls, the one-token class-attention query, output and MLP projections, the classifier |
| Weight scale | per tensor, amax / 448, at build time |
| Activation scale | static per tensor, ModelOpt max calibration on 500 images, amax / 448 |
| Outlier rule | a scale above 20x the median of the same projection in the other blocks would be `null` (fp16); measured: none |
| Dequantize type | fp16 (no non-finite output, fp32 Dequantize not needed) |

### Results

`timm/xcit_tiny_12_p16_224.fb_in1k`, batch 1, TensorRT 11.4, builder optimization level 3 (the
family default) for both engines. x is fp16 time over FP8 time.

| Model, GPU | fp16 ms | FP8 ms | x | plan MiB fp16 to FP8 |
|---|---|---|---|---|
| tiny, B200 | 0.551 | 0.543 | 1.02 | 17.1 to 12.1 (-29%) |
| tiny, B300 | 0.514 | 0.500 | 1.03 | 17.8 to 12.2 (-31%) |
| nano, B200 | 0.493 | 0.500 | 0.99 | 9.6 to 7.7 (-20%) |
| nano, B300 | 0.459 | 0.446 | 1.03 | 10.6 to 7.9 (-26%) |

Quality on 1500 held-out ImageNet validation images (batch 1, TensorRT 11.4):

| Engine | Top-1 | Agreement with PyTorch | KL mean | Non-finite |
|---|---|---|---|---|
| tiny PyTorch fp32 | 77.33% | - | - | - |
| tiny fp16 engine, B200 / B300 | 77.27% / 77.27% | 99.27% / 99.33% | 0.00008 | 0 |
| tiny FP8 engine, B200 / B300 | 77.00% / 77.20% | 97.33% / 97.47% | 0.0047 | 0 |
| nano PyTorch fp32 | 70.07% | - | - | - |
| nano fp16 engine, B200 / B300 | 70.13% / 70.07% | 99.47% / 99.53% | 0.00014 | 0 |
| nano FP8 engine, B200 / B300 | 69.93% / 70.00% | 97.13% / 96.67% | 0.0070 | 0 |

Loss against the original model: top-1 -0.07 to -0.33 point, but 2.5% (tiny) to 3.3%
(nano) of top-1 classes change (KL 0.0047 to 0.0070), mostly near-ties; a borderline
result that the ship rule accepts and records here.

### Method

- Data: 2000 ImageNet validation images from `clip-benchmark/wds_imagenet1k` (every 25th
  image of the class-sorted set). Every 4th image (500) calibrates, the other 1500 are held out for quality.
  The two sets do not overlap.
- Reference: the timm PyTorch fp32 model with the checkpoint's preprocessing (TF32 off).
  Agreement is the share of images with the same top-1 class as PyTorch; KL is the mean
  KL divergence of the softmax to PyTorch.
- Non-finite scan: the held-out images and 29 stress inputs (Gaussian noise with standard
  deviation 1, 3 and 10, constants 0, +-1, +-10), every engine, B200 and B300.
- Speed: CUDA graph replay, fp16 and FP8 engines in the same job, median of 15
  interleaved rounds of 200 calls, one GPU per job.
- TensorRT 11.1: B200 builds both engines; tiny: fp16 0.544 ms, FP8 0.545 ms (1.00x), plan 16.6 to
  11.9 MiB, FP8 agreement 97.4% on 500 held-out images; nano: 1.00x, agreement 95.8%; no
  non-finite output.

### E2E check

The FP8 case `xcit-tiny-12-p16-224-fb-in1k-fp8` (premerge) builds the bundle through the
public build, runs the native runtime and both SDK consumers, and requires the timm top-1
class and a cosine of at least 0.99 between the native logits and the timm fp32 logits.
Builds with every activation scale multiplied by 0.1 or 0.3 fail (top-1 changes). A build
with scales multiplied by 3 passes: e4m3 is a floating-point format, so an over-estimated
scale only moves the smallest values closer to zero, and its held-out quality equals the
calibrated build (agreement 97.7%, KL 0.0048).

### NVFP4

FP8 already gives no speedup at batch 1, the manifest plans are 7 to 15 MiB, so
weight reads are not the limit, and FP8 already moves the top class of 2% to 5%
of the images on the small configs. NVFP4 would lose more accuracy for no
expected speed gain.
