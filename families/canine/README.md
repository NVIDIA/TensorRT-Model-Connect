# CANINE-C

[google/canine-c](https://huggingface.co/google/canine-c) exposes the final hidden
state per Unicode code point and the model's trained CLS pooler. The bundle
provides the `text_to_token_features` and `text_to_pooled_features` tasks.
Build with FP32 on one TensorRT GPU. The profile supports one request with a
configured limit of 4 to 2,048 code points, including the special tokens added
to text input. Pretokenized input supplies the final code point IDs directly.
Requests shorter than four positions are padded internally and return only real
positions.

```bash
python -m tensorrt_model_connect build google/canine-c \
    --revision dc0eaffdff3fa9161613311c7096eeb3e133ee19 --output canine-c.bundle
trtmc encode canine-c.bundle --task text_to_token_features --text 'Café and 東京'
trtmc encode canine-c.bundle --task text_to_pooled_features --text 'Café and 東京'
```
