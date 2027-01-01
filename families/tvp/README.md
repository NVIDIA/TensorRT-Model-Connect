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

## FP8 study (not shipped)

FP8 is not offered. Measured with TensorRT 11.5 against the fp16 default, W8A8
FP8 e4m3 moves the predicted span too much on some clips, and the engine is at
most 1.08x faster.

Measured recipe: the dense convolutions of the ResNet-50 backbone (all but the
7x7 stem) and the grid encoder convolution with a weight scale per output
channel, and the query/key/value, attention output, intermediate and output
linears of the 12 encoder layers with a per-tensor weight scale (`amax / 448`);
one static per-tensor input scale per source tensor from max calibration of the
Transformers float32 model over 96 UCF101 train clips and the mirrored demo
video; fp16 Dequantize. The visual prompt, embeddings, layer norms, attention
products, pooler and grounding head stay fp16. The plan inspector shows the
quantized layers with FP8 inputs. No output was non-finite.

Engine time on one 48-frame clip (median) and quality on 104 queries (8 on the
demo video, 96 on 48 UCF101 test clips) against the Transformers float32 model
(B200 / B300):

| Quantized | B200 | B300 | Plan | Span IoU mean | Queries with IoU < 0.9 | Largest endpoint error |
|---|---|---|---|---|---|---|
| none (fp16 default) | 3.22 ms | 3.16 ms | 361 MiB | 0.999 / 0.999 | 0 / 0 | 0.04 / 0.01 s |
| convolutions and linears | 2.97 ms (1.08x) | 2.98 ms (1.06x) | 245 MiB | 0.918 / 0.917 | 24 / 24 | 1.5 / 1.9 s |
| convolutions | 2.99 ms (1.08x) | 3.05 ms (1.04x) | 325 MiB | 0.935 / 0.936 | 20 / 21 | 0.9 / 0.8 s |
| linears | 3.19 ms (1.01x) | 3.10 ms (1.02x) | 281 MiB | 0.966 / 0.963 | 12 / 10 | 0.9 / 1.8 s |

Leaving the first ResNet stage or the grid encoder in fp16 did not help (span
IoU 0.955 to 0.963 and 0.925 to 0.927, 12 and 22 queries below 0.9). A static
FP8 engine would also need input scales computed from this checkpoint stored in
the repository, and the build step reads only the checkpoint directory.
NVFP4 was not measured.
