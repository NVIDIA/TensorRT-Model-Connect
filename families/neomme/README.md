<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# NeoMME Family (`families/neomme`)

Self-contained TensorRT-Model-Connect family for `NeoMMEModel` and `NeoMMEForMaskedLM` checkpoints (for example `Hcompany/NeoMME-260M`).

## Supported Tasks and Precisions

- `image_to_token_features` (default for `NeoMMEModel`): encodes an RGB image as `<doc><img>` plus a row-major `patch_size x patch_size` patch grid and `<row>` markers with two-axis interleaved M-RoPE, returning the full contextual token sequence and normalized source-image patch footprints.
- `text_to_token_features`: encodes UTF-8 text or explicit `--token-ids` into contextual token features. UTF-8 byte offsets are returned only for text input; explicit `--token-ids` carry no offsets.
- `masked_text_to_token_scores` (default for `NeoMMEForMaskedLM`, and available on `NeoMMEModel` checkpoints with `tie_word_embeddings=true`): scores `<mask>` positions (or all positions when no `<mask>` is present) through the factorized unembedding head.
- Supported precisions: `bf16` (default), `fp16`, and `fp32`. `bf16` builds run the attention and MLP projections as bf16 GEMMs with fp32 accumulation; norms, RoPE, attention scores, the exclusive-attention correction and the residual stream stay in fp32. `fp16` and `fp32` builds keep the projections in fp32 (the fp16 range cannot hold the squared-ReLU MLP activations).
- Quantization: `--quantization fp8` (bf16 builds only) runs the MLP down projection of 16 of the 17 layers as FP8 GEMMs; the default is `none`. See [FP8 quantization](#fp8-quantization).
- `NeoMMEForRetrieval` checkpoints with trained multi-vector/dense retrieval heads are outside this family's scope.

## Speed and accuracy of the bf16 build

Engine time per request, batch 1, TensorRT 11.5, `--max-sequence-length 512`: a 512-token text and a 502-token document image. Before this change the bf16 build ran every projection as an fp32 GEMM with TF32 off and split the MLP down projection into exponent buckets (seven fp32 GEMMs per layer).

| GPU | fp32 projections (ms, text / image) | bf16 projections (ms, text / image) | speedup | engine MiB |
|---|---|---|---|---|
| B200 | 22.62 / 23.00 | 2.49 / 2.89 | 9.1x / 8.0x | 1117 -> 639 |
| B300 | 21.74 / 22.11 | 2.27 / 2.66 | 9.6x / 8.3x | 1117 -> 639 |

Against the float32 PyTorch model on held-out data (36 images: CORD-v2, FUNSD and other document pages plus ImageNet photos; 24 texts; the same texts with 15% of the tokens masked): last-hidden-state relative L2 error 0.038 (images, mean) and at most 0.027 (texts), masked-token top-1 agreement 99.8%, KL 8.5e-5. The PyTorch model run in bf16 lands at 0.082, 0.049, 97.6% and 2.0e-3 on the same data, so the bf16 engine stays well inside the bf16 noise floor.

## FP8 quantization

`--quantization fp8 --precision bf16` builds the MLP `down_proj` of every layer as an FP8 (e4m3) W8A8 GEMM with static per-tensor scales. No FP8 checkpoint of NeoMME exists, so the weights are quantized from the original checkpoint while the engine builds (one scale per tensor, `max(abs(w)) / 448`) and are never stored. The input scales in `fp8_activation_scales.json` come from ModelOpt `FP8_DEFAULT_CFG` max calibration (developer tool `calibrate_fp8_scales.py`) over 84 CORD-v2 and FUNSD training pages and 150 code, math and stem prompts of `nvidia/Nemotron-Post-Training-Dataset-v1`, each also with 15% of its tokens masked. The input of `layers.5.mlp.down_proj` has an outlier scale (more than 20 times the median), so that projection stays bf16: 16 of 17 layers run in FP8. A model config without a table, or a table that does not match the model, fails the build and names the calibration tool.

Measured with TensorRT 11.5, batch 1, `--max-sequence-length 512`, on the held-out data of the section above (reference: the float32 PyTorch model):

| Build | B200 ms (text 512 / image 502 / text 64) | B300 ms (text 512 / image 502 / text 64) | engine MiB | image rel. L2 (mean / max) | text rel. L2 (max) | masked top-1 | KL |
|---|---|---|---|---|---|---|---|
| bf16 (default) | 2.49 / 2.89 / 1.05 | 2.27 / 2.66 / 0.97 | 639 | 0.038 / 0.064 | 0.027 | 99.8% | 8.5e-5 |
| FP8 `down_proj` (shipped) | 2.54 / 2.95 / 1.03 | 2.33 / 2.72 / 0.96 | 584 | 0.078 / 0.133 | 0.047 | 98.6% | 1.7e-3 |
| FP8, all seven projections (not shipped) | 2.45 / 2.85 / 0.99 | 2.24 / 2.63 / 0.99 | 466 | 0.215 / 0.259 | 0.211 | 94.9% | 3.0e-2 |
| PyTorch bf16 (noise floor) | - | - | - | 0.082 / 0.134 | 0.049 | 97.6% | 2.0e-3 |

- FP8 `down_proj` runs at 0.97x to 1.02x of the bf16 build on both GPUs and makes the engine 9% smaller. Its error is twice the error of the bf16 engine but stays at the level of the PyTorch model run in bf16. No output is non-finite.
- Quantizing the query, key, value, gate, output and up projections as well gives a 27% smaller engine but almost no speed gain (0.98x to 1.06x) and 2.6 times the error of PyTorch bf16. A PyTorch fake-quantization of the same recipe gives the same error (image rel. L2 0.216), so the loss comes from the FP8 format, not from TensorRT; per-channel weight scales do not help (0.161 for weights only, against 0.166 per tensor). These projections stay bf16.
- At batch 1 the encoder is not bound by the GEMMs, so FP8 does not make it faster. NVFP4 was not tried.

The premerge cases `neomme-260m-fp8-image`, `-text` and `-mlm` check the FP8 engine against the float32 PyTorch model:

| Case | Relative L2 gate / measured | Cosine gate / measured | Token p90 gate / measured | Scales x0.1 | Scales x0.3 |
|---|---|---|---|---|---|
| `neomme-260m-fp8-image` | 0.12 / 0.092 | 0.993 / 0.9958 | 0.08 / 0.048 | rel. L2 0.247, p90 0.379 (fails) | p90 0.182 (fails) |
| `neomme-260m-fp8-text` | 0.07 / 0.033 | 0.997 / 0.99945 | 0.06 / 0.036 | rel. L2 0.169, p90 0.272 (fails) | p90 0.087 (fails) |
| `neomme-260m-fp8-mlm` | 0.11 / 0.086 | 0.9995 / 0.99986 | - | rel. L2 0.115 (fails) | rel. L2 0.042 (passes) |

"Token p90" is the 90th percentile over tokens of the per-token relative L2 error. The measured values are the same on B200 and B300. Builds with all activation scales multiplied by 0.1 or 0.3 (inputs clipped) fail the FP8 cases. On other GPUs TensorRT can choose other kernels, which raises the error of a few tokens; the whole-matrix gates leave room for that. Clipped scales raise the error of most tokens, so the per-token percentile catches them while kernel changes barely move it.

## Assets and Provenance

Test image fixtures under `tests/data/` are recorded in the repository root `ASSET_LICENSES.md`. Third-party code and specification notices are in `NOTICE`.
