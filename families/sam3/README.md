# SAM3

This family builds `facebook/sam3` for `text_prompted_segmentation` as a bundle
of TensorRT plans: the CLIP text encoder (24 layers, hidden 1024, 32 tokens),
the vision plan (ViT-L, 32 blocks, 1008 x 1008 image, plus the FPN necks), the
detector core (DETR encoder and decoder, mask head) and the video tracker plans.
Batch size is 1. The family builds `fp16` by default; `--precision fp32`
builds the previous default. `--quantization fp8` runs the text encoder
projections in FP8 (see FP8 quantization); the default stays `none`.

## Precision

| Plan | `fp16` (default) | `fp32` |
|---|---|---|
| Text encoder (`engine.plan`) | fp16 (layer norms through the TensorRT normalization layer) | fp32 |
| Vision (`vision.plan`) | ViT blocks (residual stream, layer norms, GELU, GEMMs, attention) and both necks in fp16; patch embedding, pre-norm and outputs fp32 | residual stream, norms, GELU and necks fp32; GEMMs and attention fp16 |
| Detector core (`core.plan`) | fp32 with fp16 attention and encoder MLP (same plan for both) | same |
| Video tracker plans | unchanged (own fixed schedule) | same |

Plan inputs and outputs are the same for both precisions (fp32 features), so
the runtime and the bundle format do not change. The core stays on its fp32
schedule: an fp16 core is 1.18x faster on its own but lowers the box IoU
against PyTorch from 0.997 to 0.988.

Measured on TensorRT 11.4.0.106, batch 1, one request = text + vision + core
plans in one CUDA graph; median of 9 interleaved rounds per build, median of 3
builds per precision, all built and timed in one job per GPU through the
family `build()`:

| GPU | `fp32` request (ms) | `fp16` request (ms) | Speedup | Text fp32 / fp16 | Vision fp32 / fp16 | Core |
|---|---|---|---|---|---|---|
| B200 | 18.590 | 15.054 | 1.23x | 1.387 / 0.801 | 13.591 / 10.819 | 3.75 |
| B300 | 17.142 | 13.979 | 1.23x | 1.326 / 0.768 | 12.442 / 9.978 | 3.38 |

Plan size: text 1348.8 to 675.4 MiB, vision 1044.0 to 1014.3 MiB; bundle
2769 to 2066 MiB.

Quality against PyTorch fp32 `Sam3Model` on 361 held-out prompt and image
pairs (the FP8 study set below; 712 reference instances):

| GPU | Build | mask IoU mean (p5) | semantic IoU | box IoU | score abs err | same instance count | FPN cosine (min, 3 levels) |
|---|---|---|---|---|---|---|---|
| B200 | fp32 | 0.9992 (0.9964) | 0.9994 | 0.9985 | 0.0011 | 0.992 | 0.99993 / 0.99980 / 0.99966 |
| B200 | fp16 | 0.9992 (0.9960) | 0.9993 | 0.9984 | 0.0013 | 0.989 | 0.99993 / 0.99977 / 0.99962 |
| B300 | fp32 | 0.9975 (0.9955) | 0.9994 | 0.9970 | 0.0019 | 0.995 | 0.99991 / 0.99969 / 0.99953 |
| B300 | fp16 | 0.9974 (0.9946) | 0.9992 | 0.9969 | 0.0026 | 0.992 | 0.99989 / 0.99972 / 0.99952 |
| B300 | fp16 core (not shipped) | 0.9982 (0.9945) | 0.9992 | 0.9883 | 0.0027 | 0.992 | - |

No non-finite output in either build on the 361 pairs, on five stress images
(noise with std 1, 3 and 10, all black, all white) with three prompts each, and
on 98 prompts through the fp16 text plan (held-out prompts, empty, one letter,
a 40-word run, punctuation, digits). Largest activation in PyTorch fp32
(forward hooks, 12 images and the stress images): vision blocks 331, text
blocks 1221, detector core 139; all well inside the fp16 range.

TensorRT 11.1.0.106 (one build per precision): request 18.336 to 15.618 ms
(1.17x, B200) and 17.099 to 14.028 ms (1.22x, B300); mask IoU 0.9992 to
0.9992 (B200) and 0.9988 to 0.9990 (B300), box IoU 0.9985 to 0.9985 and 0.9983
to 0.9982; no non-finite output.

## FP8 quantization

`--quantization fp8` (with the default `--precision fp16`, or `fp32`) quantizes
the text encoder of the original `facebook/sam3` checkpoint at build time. The
vision, detector core and video tracker plans are the same as in the default
bundle. No FP8 or NVFP4 checkpoint of SAM3 exists, and no official quantization
config exists for it; the recipe follows the public ModelOpt and Edge-LLM
guidelines for text encoders (attention and MLP linears quantized; embeddings,
norms and the output projection kept) and for multi-tower models (the image
tower kept in high precision when it loses quality).

### Summary

TensorRT 11.4.0.106, batch 1, against the `fp16` default bundle:

| Item | default (`fp16`) | `fp16` + FP8 text | FP8 vs default |
|---|---|---|---|
| Request (text + vision + core), B200 / B300 | 15.017 / 14.035 ms | 14.954 / 13.974 ms | 1.004x / 1.004x |
| Text plan time, B200 / B300 | 0.802 / 0.774 ms | 0.735 / 0.707 ms | 1.09x / 1.09x |
| Text plan size | 675.4 MiB | 411.7 MiB | -39% |
| Bundle size (all plans) | 2070.6 MiB | 1806.9 MiB | -12.7% |
| Mask IoU vs PyTorch fp32, B200 / B300 (mean, 361 pairs) | 0.9992 / 0.9974 | 0.9990 / 0.9961 | -0.0002 / -0.0013 |
| Non-finite outputs | 0 | 0 | none |

The gain is the size: the text plan is 39% smaller and the bundle 12.7%
smaller. The request is not slower. The quality loss is small but real: on B300
the mask IoU against PyTorch goes from 0.9974 to 0.9961 and the box IoU from
0.9968 to 0.9954.

### Recipe

| Choice | Decision |
|---|---|
| Quantized (text encoder, 24 blocks) | `self_attn` q, k and v (one shared Quantize on the layer-norm output), `mlp.fc1`, `mlp.fc2`; on the `fp32` text plan also `self_attn.out_proj` |
| Kept in the plan precision | `self_attn.out_proj` on the `fp16` text plan (TensorRT 11.4 has no FP8 implementation for a Quantize right after the fused attention; see TensorRT note), token and position embeddings, layer norms, attention matmuls, `text_projection` |
| Not quantized | the vision plan, the detector core and the tracker plans (see Why the other plans stay) |
| Graph | `activation -> Quantize -> Dequantize(fp16) -> MatMul`, weight `FP8 constant -> Dequantize(fp16)`; on the `fp32` text plan a cast to fp16 in front and back to fp32 behind |
| Weight scale | per tensor, amax / 448, at build time (nothing FP8 stored) |
| Activation scale | static, per tensor; ModelOpt 0.46.1 `FP8_DEFAULT_CFG` (max calibration) on the PyTorch `Sam3Model` text encoder (fp32) with 280 prompts (the 80 COCO object names, each also with an adjective and with a context phrase, and 40 longer noun phrases; `calibrate_fp8_scales.py`), padded to 32 tokens; no image is needed |
| Outlier rule | a scale above 20x the median of the same projection stays in the plan precision (`null` in the file); measured: no outlier (largest ratio 12.4x, `layers.0.mlp.fc2`) |
| Scale file | `fp8_activation_scales.json`, keyed by the text config plus two weight sums, so another checkpoint does not reuse the table; a missing projection is an error |
| Checks | an already-quantized checkpoint, `bf16`, NVFP4 and tensor parallelism are refused |

### Method

- GPUs: B200 and B300, one GPU per job; TensorRT 11.4.0.106 (target) and
  11.1.0.106. The default and the FP8 bundles are built through the family
  `build()`; the text plan is built three times per variant (11.4) and the
  median of the per-build medians is reported.
- Speed: the three plans of one request (text, vision, core) captured in one
  CUDA graph, 20 replays per sample, 9 interleaved rounds.
- Quality: PyTorch fp32 `Sam3Model` (Transformers 5.17.0) on the same
  preprocessed pixels and tokens; `detection-datasets/coco` validation, 400
  images at a fixed stride, 100 held-out images give 361 prompt and image
  pairs (181 present-category prompts, 100 absent-category prompts, 80 noun
  phrases that are not calibration prompts). 288 x 288 mask logits, sigmoid,
  bilinear to the image size, threshold 0.5; score = sigmoid(logit) x
  sigmoid(presence), kept above 0.5; instances compared by query slot.
- Non-finite scan: the 361 pairs, five stress images (noise with std 1, 3 and
  10, all black, all white) with three prompts each, and 99 prompts through
  each text plan (held-out prompts, empty, one letter, a 40-word run, a
  200-letter word, punctuation, digits).

### Results

Speed, ms (x is default time over FP8 time):

| GPU | TensorRT | request default | request FP8 | x | text default | text FP8 |
|---|---|---|---|---|---|---|
| B200 | 11.4 | 15.017 | 14.954 | 1.004 | 0.802 | 0.735 |
| B300 | 11.4 | 14.035 | 13.974 | 1.004 | 0.774 | 0.707 |
| B200 | 11.1 | 15.565 | 15.480 | 1.006 | 0.822 | 0.733 |
| B300 | 11.1 | 14.101 | 14.014 | 1.006 | 0.795 | 0.703 |

Quality against PyTorch fp32, 361 pairs:

| GPU, TensorRT | Build | mask IoU mean (p5) | box IoU | score abs err | same instance count | text feature cos (min) |
|---|---|---|---|---|---|---|
| B200, 11.4 | default | 0.9992 (0.9955) | 0.9984 | 0.0013 | 0.992 | 1.0000 |
| B200, 11.4 | FP8 | 0.9990 (0.9955) | 0.9984 | 0.0020 | 0.986 | 0.9968 |
| B300, 11.4 | default | 0.9974 (0.9946) | 0.9968 | 0.0027 | 0.992 | 1.0000 |
| B300, 11.4 | FP8 | 0.9961 (0.9943) | 0.9954 | 0.0037 | 0.992 | 0.9968 |
| B200, 11.1 | default | 0.9992 | 0.9984 | 0.0013 | 0.989 | 1.0000 |
| B200, 11.1 | FP8 | 0.9990 | 0.9983 | 0.0021 | 0.986 | 0.9968 |
| B300, 11.1 | default | 0.9979 | 0.9972 | 0.0018 | 0.989 | 1.0000 |
| B300, 11.1 | FP8 | 0.9976 | 0.9971 | 0.0023 | 0.981 | 0.9968 |

No non-finite output in any build. The FP8 text plan on the `fp32` precision
(all four projections, fp16 islands) gives the same mask IoU (0.9990 B200,
0.9960 B300) but is slower than the fp16 text plan (0.992 against 0.802 ms on
B200), so `fp16` is the precision to use with FP8.

The premerge case `sam3-fp8` (`tests/manifests/sam3-fp8.json`, native runtime
against the Transformers reference, prompt "car") uses tighter thresholds than
the default case (mask IoU >= 0.999, box IoU >= 0.9995, score error <= 0.001),
so that an FP8 build with too small activation scales fails:

| GPU | Build | mask IoU | box IoU | score abs error | Result |
|---|---|---|---|---|---|
| B200 | FP8 | 0.99980 | 0.99991 | 1.2e-04 | pass |
| B300 | FP8 | 0.99977 | 0.99994 | 2.4e-05 | pass |
| B200 / B300 | FP8, activation scales x0.1 | 0.9970 / 0.9970 | 0.9975 / 0.9976 | 0.076 / 0.078 | fail |
| B200 / B300 | FP8, activation scales x0.3 | 0.9986 / 0.9986 | 0.9988 / 0.9988 | 0.0020 / 0.0021 | fail |
| B200 | FP8, activation scales x3 | 0.99980 | 0.99993 | 1.0e-04 | pass (e4m3 keeps large values; only resolution near zero is lost) |

### TensorRT note

On TensorRT 11.4 the fp16 text plan with `self_attn.out_proj` in FP8 fails to
build ("TRT engine serialization failed", the Quantize follows the fused
attention directly); TensorRT 11.1 builds it (text plan 387.9 MiB, same mask
IoU). The `fp32` text plan builds with `out_proj` in FP8 on both versions
because the attention context reaches the Quantize through a cast. Retest on
newer TensorRT releases.

### Why the other plans stay

- Vision plan (about 72% of a request): static per-tensor FP8 of its
  projections lowers the mask IoU against PyTorch from 0.9975 to about 0.96
  for at most 1.11x on that plan, and no subset of the projections keeps the
  quality. Measured before the fp16 default, against the fp32 vision plan:

Vision plan, FP8 of q/k/v, `fc1` and `fc2` of all 32 blocks (scratch, B300,
TensorRT 11.4, 281 pairs, text plan default): 11.24 ms against 12.48 ms (1.11x),
653 MiB against 1044 MiB, mask IoU 0.9606 against 0.9975. TensorRT 11.1: 11.55
ms against 12.53 ms (1.08x), mask IoU 0.9634 against 0.9990. Subsets (same job,
TensorRT 11.4):

| FP8 projections of the vision plan | vision ms | mask IoU | IoU >= 0.9 | score abs err |
|---|---|---|---|---|
| none (default) | 12.48 | 0.9975 | 0.9986 | 0.0020 |
| q/k/v | 12.19 | 0.9797 | 0.9788 | 0.0243 |
| `fc1` | 12.04 | 0.9745 | 0.9774 | 0.0249 |
| `fc2` | 11.86 | 0.9891 | 0.9929 | 0.0161 |
| `fc1` + `fc2` | 11.45 | 0.9709 | 0.9774 | 0.0237 |
| q/k/v + `fc1` + `fc2` | 11.21 | 0.9607 | 0.9605 | 0.0346 |
| all, first 4 blocks kept | 11.35 | 0.9729 | 0.9746 | 0.0285 |
| all, the 4 global-attention blocks kept | 11.36 | 0.9638 | 0.9676 | 0.0293 |

A fake-quant run of the same recipe on the PyTorch model (16 images) gives a
relative error of the deepest FPN map of 0.111 (the engine: 0.111; weights only
0.060, activations only 0.101; half the activation scale 0.158), so TensorRT
runs the recipe as written and the loss comes from static per-tensor FP8 on
this ViT-L.

- Detector core: about 470 small kernels, no kernel above 0.14 ms; not worth
  quantizing.

### NVFP4

Measured (scratch, B300, TensorRT 11.4, 281 pairs): NVFP4 MLP projections
(block-16 scales) with FP8 attention projections. Text encoder 1.037 ms against
0.927 ms for FP8 (slower), mask IoU 0.9954 against 0.9975; vision plan 11.39
ms against 11.24 ms for FP8, mask IoU 0.9337 (5th percentile 0.63). All outputs
finite. Not pursued: the text encoder is not weight-bandwidth bound at 32 rows,
and the vision plan is compute and elementwise bound at 5184 tokens.

### What was not tried

| Item | Note |
|---|---|
| Percentile or entropy calibration, per-channel weights for the vision plan | not measured |
| Batch greater than 1 (the family builds batch 1 only), the video tracker plans | not measured |
| H100, other SAM3 checkpoints | not measured |
| Segmentation benchmark against ground truth | not measured; quality is against PyTorch fp32 |

### When to revisit

- A recipe that keeps the vision plan at the floor (mask IoU about 0.997) with
  a clear speedup; that plan is where the request time is.
- A TensorRT release that builds `self_attn.out_proj` in FP8 on the fp16 text
  plan (TensorRT 11.1 does).
- A caller that encodes many prompts per image: the text encoder share grows.
