# VideoPrism LvT Base

The family supports [MHRDYN7/videoprism-lvt-base-f16r288](https://huggingface.co/MHRDYN7/videoprism-lvt-base-f16r288)
with FP32 TensorRT engines and one sample at a time. The default Task,
`text_video_to_relevance`, takes 16 ordered RGB frames at 288 × 288 and returns
one raw similarity logit for each supplied text candidate in its original order.
`text_image_to_relevance` repeats one 288 × 288 RGB image across the 16-frame
profile and returns the text–image embedding similarity.

Both Tasks accept up to 4,096 UTF-8 bytes per text query. The tokenizer
then truncates to 64 tokens and right-pads the
remaining positions. The TensorRT graph keeps attention, reductions and
normalization in FP32. Test asset attribution is in
[ASSET_LICENSES.md](../../ASSET_LICENSES.md).
