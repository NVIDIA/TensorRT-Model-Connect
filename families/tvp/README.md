# TVP

[Intel/tvp-base](https://huggingface.co/Intel/tvp-base) locates the moment in a
video described by a text query. Load a local checkpoint and build the
`text_video_to_temporal_span` Task in FP32 with the TensorRT backend. The Task
accepts 48 ordered RGB8 frames and the original clip duration. It maintains
aspect ratio, applies the checkpoint normalization and pads each frame to 448
by 448. The two predicted positions are returned in seconds from clip start.

The E2E testcase uses Intel's pinned `AK2KG.mp4` demo to compare query-dependent
endpoints from the C++ SDK with the official Transformers implementation.
