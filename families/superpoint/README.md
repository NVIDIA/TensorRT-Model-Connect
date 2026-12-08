# SuperPoint dense features

This first implementation supports one preprocessed 480 × 640 grayscale image
from the pinned Magic Leap checkpoint. Its spatial-feature outputs are the
dense pixel score map before non-maximum suppression and the normalized
stride-eight descriptor grid. The sparse keypoint and descriptor operation
requires a public keypoint detection contract.

The E2E uses the maintainer-provided vehicle photograph and a brick wall photograph distributed under CC0. See [ASSET_LICENSES.md](../../ASSET_LICENSES.md) for both sources.
