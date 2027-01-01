# TVP

[Intel/tvp-base](https://huggingface.co/Intel/tvp-base) locates the moment in a
video described by a text query. Load a local checkpoint and build the
`text_video_to_temporal_span` Task with the TensorRT backend, in fp16 by
default or in FP32 (`--precision fp32`). The Task accepts 48 ordered RGB8
frames and the original clip duration. It maintains aspect ratio, applies the
checkpoint normalization and pads each frame to 448 by 448. The two predicted positions are returned in seconds from clip start.

The E2E testcase uses Intel's pinned `AK2KG.mp4` demo to compare query-dependent
endpoints from the C++ SDK with the official Transformers implementation.

## Precision

The default build runs every layer of the grounding network in fp16. The engine
inputs (token IDs, mask, normalized frames) and the output stay FP32, so the
runtime is the same for both precisions. `--precision fp32` builds the previous
FP32 engine (TF32 off).

Measured with TensorRT 11.5 on one 48-frame clip (engine time, median) and on
104 queries (8 on the demo video, 96 on 48 UCF101 test clips) against the
Transformers float32 model:

| Precision | B200 | B300 | Plan | Endpoint error mean / max | Span IoU mean / lowest |
|---|---|---|---|---|---|
| FP32 | 37.2 ms | 36.0 ms | 754 MiB | < 0.0001 s | 1.000 / 1.000 |
| fp16 (default) | 3.24 ms (11.5x) | 3.17 ms (11.3x) | 361 MiB | 0.0010 to 0.0012 s / 0.045 s | 0.999 / 0.978 |

The fp16 engine takes about 4 minutes to build (FP32: under 1 minute). bf16 is
not offered: it was slower (4.2 ms) and its endpoint error on the demo video
was 15 to 20 times the fp16 error.
