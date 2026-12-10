# VideoPrism LvT Base

The family supports [MHRDYN7/videoprism-lvt-base-f16r288](https://huggingface.co/MHRDYN7/videoprism-lvt-base-f16r288)
with FP32 TensorRT engines and one sample at a time. The default Task,
`text_video_to_relevance`, takes 16 ordered RGB frames at 288 × 288 and returns
probabilities over the supplied text candidates in their original order.
`text_image_to_relevance` repeats one 288 × 288 RGB image across the 16-frame
profile and returns the text–image embedding similarity.

The native tokenizer truncates candidate text to 64 tokens and right-pads the
remaining positions. The TensorRT graph keeps attention, reductions and
normalization in FP32. Test asset attribution is in
[ASSET_LICENSES.md](../../ASSET_LICENSES.md).
