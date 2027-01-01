# SuperGlue Indoor

The TensorRT bundle (fp16 matcher by default, see Precision) matches keypoints
in one pair of 480 × 640 grayscale RGB inputs. It runs the checkpoint's
SuperPoint detector and a masked SuperGlue matcher. Its matcher supports up to
2048 candidate points per image.

The E2E uses two overlapping crops of a NASA astronaut photograph owned by
the family as a test fixture. See [ASSET_LICENSES.md](../../ASSET_LICENSES.md)
for the source and public-domain terms.

## Precision

The default build runs the matcher's keypoint encoder, attentional GNN and
final projection in fp16; `--precision fp32` builds the previous all-fp32
bundle (TF32 off). The SuperPoint detector, the keypoint inputs, the
descriptor similarity, the Sinkhorn optimal transport and the match selection
stay fp32 in both builds, so both return the same keypoints.

TensorRT 11.5, the E2E image pair (373 matches), native request (median of 7
rounds of 30):

| GPU | fp32 ms | fp16 ms | fp16 vs fp32 | bundle MiB fp32 / fp16 |
|---|---|---|---|---|
| B200 | 12.87 | 11.37 | 1.13x | 57.4 / 34.9 |
| B300 | 15.70 | 14.20 | 1.11x | 57.4 / 34.9 |

Quality against Transformers fp32 on 27 pairs (24 overlapping crop pairs of
repository test images with a known shift, two stereo pairs and the E2E pair):
the same keypoint counts on every pair, 99.2% to 99.5% of the same matches
(lowest pair 95.0%, E2E pair 100%), matching scores within 0.12, and the number
of matches within 3 pixels of the known shift unchanged (5105 for Transformers
fp32, 5106 to 5112 for fp16 builds); no non-finite output.

An fp16 detector saves another 1.6 ms on the GPU, but its 0.005 score cutoff
and non-maximum suppression then change the keypoint set on most pairs (92% of
the same matches on average, lowest pair 70%), so the detector stays fp32.

## FP8 study (not shipped)

TensorRT 11.5, measured against the fp16 default on the same 27 pairs. Recipe:
FP8 (e4m3) Quantize and Dequantize on the input (static per-tensor scale from
the maximum over 12 calibration pairs of other repository images) and on the
weight (per-output-channel scale) of the GNN linear layers, inserted in the
matcher graph. The plan inspector shows FP8 GEMM kernels for every quantized
layer. Matcher engine time at the E2E pair's 432 points:

| GPU | Variant | Matcher ms | vs fp16 | Matcher plan MiB | Same matches as Transformers fp32 (mean / lowest pair) | Matches within 3 px |
|---|---|---|---|---|---|---|
| B200 | fp16 (default) | 4.01 | 1.00x | 26.1 | 99.5% / 95.6% | 5108 |
| B200 | FP8, all 108 GNN linears | 3.98 | 1.01x | 15.7 | 86.8% / 43.3% | 4926 |
| B200 | FP8, 36 MLP linears | 3.94 | 1.02x | 20.1 | 87.8% / 46.9% | 4950 |
| B200 | FP8, 72 attention linears | 4.09 | 0.98x | 22.2 | 93.9% / 63.5% | 5100 |
| B300 | fp16 (default) | 3.81 | 1.00x | 26.1 | 99.2% / 95.0% | 5112 |
| B300 | FP8, all 108 GNN linears | 3.76 | 1.01x | 15.7 | 87.0% / 45.8% | 4974 |
| B300 | FP8, 36 MLP linears | 3.74 | 1.02x | 20.0 | 86.7% / 46.4% | 4921 |
| B300 | FP8, 72 attention linears | 3.81 | 1.00x | 22.2 | 94.2% / 64.1% | 5088 |

Transformers fp32 has 5105 matches within 3 pixels of the known shift. The GNN
GEMMs are small (432 × 256 rows by 256 or 512 columns), so FP8 saves at most 2%
of the matcher time, which is mostly attention and the 100 Sinkhorn
iterations, while it changes 6% to 13% of the matches (fp16: under 1%) and
moves matching scores by up to 0.99. FP8 on the detector convolutions (all but
the first) gives the same detector time as fp16 and changes the keypoint set on
almost every pair (27% of the same matches). FP8 is not shipped; NVFP4 was not
tried.
