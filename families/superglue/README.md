# SuperGlue Indoor

The FP32 TensorRT bundle matches keypoints in one pair of 480 × 640 grayscale
RGB inputs. It runs the checkpoint's SuperPoint detector and a masked
SuperGlue matcher. Its matcher supports up to 2048 candidate points per image.

The E2E uses two real camera frames copied from the repository's GR00T N1.7
fixture. The source episodes and license are described in
[ASSET_LICENSES.md](../../ASSET_LICENSES.md).
