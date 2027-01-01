# VideoPrism LvT Base

The family supports [MHRDYN7/videoprism-lvt-base-f16r288](https://huggingface.co/MHRDYN7/videoprism-lvt-base-f16r288)
with fp16 (default) or FP32 TensorRT engines and one sample at a time. The default Task,
`text_video_to_relevance`, takes 16 ordered RGB frames at 288 × 288 and returns
one raw similarity logit for each supplied text candidate in its original order.
`text_image_to_relevance` repeats one 288 × 288 RGB image across the 16-frame
profile and returns the text–image embedding similarity.

Both Tasks accept up to 4,096 UTF-8 bytes per text query. The tokenizer
then truncates to 64 tokens and right-pads the
remaining positions. Test asset attribution is in
[ASSET_LICENSES.md](../../ASSET_LICENSES.md).

## Precision

`--precision fp16` (default) runs the matrix multiplies, attention and activations
in fp16; the layer norms take their statistics in fp32, and the engine inputs, the
embedding normalization and the scores stay fp32. `--precision fp32` builds the
previous FP32 graph (TF32 off).

TensorRT 11.5, one 16-frame clip and three candidates (video engine + three text
engine runs):

| GPU | FP32 | fp16 | Speedup |
|---|---|---|---|
| B200 | 33.00 ms | 4.76 ms | 6.9x |
| B300 | 31.67 ms | 5.17 ms | 6.1x |

Plans: video 528 → 271 MiB, text 419 → 210 MiB. On 105 UCF101 clips
(16 frames each, ten action prompts plus 28 other texts) the fp16 engines stay at
embedding cosine ≥ 0.9996 to the FP32 PyTorch reference, the largest score error is
0.0025, and the top prompt matches the reference on 104 of 105 clips; no non-finite output.
