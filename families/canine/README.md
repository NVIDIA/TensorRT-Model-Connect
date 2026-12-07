# CANINE-C

[google/canine-c](https://huggingface.co/google/canine-c) exposes the final hidden
state per Unicode code point and the model's trained CLS pooler. The bundle
provides the `text_to_token_features` and `text_to_pooled_features` tasks.
It builds in fp16 by default on one TensorRT GPU; `--precision fp32` builds the
float32 engine and `--precision fp16 --quantization fp8` an FP8 engine (see FP8
quantization). The profile supports one request with a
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

## FP8 quantization

`--precision fp16 --quantization fp8` quantizes the original checkpoint while
the engine is built; no FP8 weights are stored. No FP8 checkpoint of CANINE
exists, so the recipe follows the small-encoder guideline (ModelOpt and
Edge-LLM public recipes): every transformer linear W8A8.

| Part | Precision |
|---|---|
| query/key/value (one shared input scale), attention output, intermediate and output dense of the 12 molecule layers and of the initial and final character layers | FP8 e4m3: weight scale per output channel (`amax / 448`, floor 2^-24), static per-tensor input scale |
| hash embeddings, convolutions, layer norms, GELU, attention products and softmax, pooler | fp16 |

The input scales are `max(abs(input)) / 448` over the calibration text
(`calibrate_fp8_scales.py`: 160 cnn_dailymail articles cut to 510 characters
and 32 sequences of 2,046 characters), stored in `fp8_activation_scales.json`.
A scale above 20 times the median of its kind would stay fp16 (none did).
Leaving any one projection kind in fp16 improved the mean token cosine by at
most 0.0007, so all of them are quantized.

TensorRT 11.4, engine time against the fp16 default (128 / 512 / 2,048 code
points):

| GPU | fp16 | FP8 | speed |
|---|---|---|---|
| B200 | 0.43 / 0.50 / 1.05 ms | 0.40 / 0.50 / 1.06 ms | 1.08x / 1.00x / 0.99x |
| B300 | 0.43 / 0.51 / 1.12 ms | 0.38 / 0.45 / 0.94 ms | 1.13x / 1.13x / 1.19x |

The plan is 161 MiB instead of 255 MiB. On the same 115 held-out texts the
FP8 features have mean token cosine 0.9975 (1% quantile 0.992) and pooler
cosine 0.9976 against the float32 engine; the relative L2 per row is 0.16
(median over texts, largest 0.37). No output is non-finite on random, repeated
and empty inputs. The FP8 E2E cases bound the relative L2 per row at 0.4
(measured at most 0.20 on B300); activation scales scaled by 0.1 or 0.3 give
0.57 or more on the character rows and fail them.
