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
