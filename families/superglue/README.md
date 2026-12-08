# SuperGlue Indoor

The FP32 TensorRT bundle matches keypoints in one pair of 480 × 640 grayscale
RGB inputs. It runs the checkpoint's SuperPoint detector and a masked
SuperGlue matcher. Its matcher supports up to 2048 candidate points per image.

The E2E uses two overlapping crops of a NASA astronaut photograph owned by
the family as a test fixture. See [ASSET_LICENSES.md](../../ASSET_LICENSES.md)
for the source and public-domain terms.
