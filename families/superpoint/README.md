# SuperPoint dense features

This first implementation supports one preprocessed 480 × 640 grayscale image
from the pinned Magic Leap checkpoint. Its spatial-feature outputs are the
dense pixel score map before non-maximum suppression and the normalized
stride-eight descriptor grid. The sparse keypoint and descriptor operation
requires a public keypoint detection contract.

The E2E uses two real images already distributed by the repository. The photo
is a byte-identical copy of the maintainer-provided vehicle photograph described in
[ASSET_LICENSES.md](../../ASSET_LICENSES.md). The office frame is a byte-identical
copy of the GR00T N1.7 recorded observation at episode 1262, frame 40, described
in the same file.
