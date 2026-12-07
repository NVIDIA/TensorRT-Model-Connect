# CANINE-C

[google/canine-c](https://huggingface.co/google/canine-c) exposes the final hidden
state per Unicode code point and the model's trained CLS pooler. The bundle
provides the `text_to_token_features` and `text_to_pooled_features` tasks.
It builds in fp16 by default on one TensorRT GPU; `--precision fp32` builds the
float32 engine. The profile supports one request with a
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

## Precision

The fp16 engine stores every weight in fp16 and runs the hash embeddings, the
convolutions, the layer norms, the attention and the pooler in fp16; both
outputs stay float32. Engine time on TensorRT 11.4 (128 / 512 / 2,048 code
points):

| GPU | fp32 | fp16 (default) |
|---|---|---|
| B200 | 1.76 / 2.99 / 8.98 ms | 0.43 / 0.50 / 1.05 ms |
| B300 | 1.77 / 2.59 / 8.63 ms | 0.43 / 0.51 / 1.12 ms |

The plan is 255 MiB instead of 506 MiB. On 115 held-out texts (WikiText-2
test paragraphs of 512 and 2,048 characters and multilingual samples) the fp16
features differ from the float32 engine by at most 1.2% (relative L2 per row,
median 0.6%); mean token cosine 0.99999. The fp16 E2E cases bound the relative
L2 at 0.05.
