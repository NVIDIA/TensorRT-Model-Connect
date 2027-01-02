# Nougat-base

The `nougat` family reads a single document-page image and returns the
checkpoint's decoded Markdown text through `images_text_to_text`. It supports
[facebook/nougat-base](https://huggingface.co/facebook/nougat-base) in fp16
(the default) and FP32 with TensorRT, single-image batches and greedy decoding. The checkpoint is
distributed under CC BY-NC 4.0.

```sh
python -m pip install -r families/nougat/requirements.txt
python -m tensorrt_model_connect build facebook/nougat-base \
  --revision abfecedbb34367c820e233f710fdc7f54e6ab249 -o nougat.bundle
trtmc run nougat.bundle --image page.png --prompt ""
```

The encoder crops the page margins, fits its contents into the checkpoint's
896 × 672 canvas, and encodes the image once. The mBART decoder reuses its
projected image features and the keys and values from previous decoding steps.
Set `--set max_new_tokens=256` at runtime to impose a generation limit within
the bundle capacity. The text part is empty because Nougat accepts a page
without an instruction. The result is raw tokenizer-decoded text suitable for
applications that want to apply their own Markdown post-processing.

Preprocessing rejects pages for which either pass of a resize would produce
more than 8 Mi pixels. The limit bounds temporary resize work on elongated
inputs while preserving the reference pixel pipeline for accepted pages.

## Precision

The default build runs the Swin encoder and the mBART decoder in fp16: the
weights, the activations, the projected image features and the decode cache are
fp16, while the page pixels enter and the logits leave the engines as FP32.
`--precision fp32` builds the previous FP32 engines.

TensorRT 11.5, default bundle (decode capacity 4096), on the first four pages of
six arXiv papers (24 pages, 22,777 generated tokens); request time is the sum of
the encoder-plus-first-token and decode times the runtime reports:

| Build | B200 request | B200 decode per token | B300 request | B300 decode per token | Bundle |
|---|---|---|---|---|---|
| FP32 | 29.04 s | 1.26 ms | 31.69 s | 1.37 ms | 1.31 GiB |
| fp16 (default) | 23.91 s (1.21x) | 1.04 ms | 25.90 s (1.22x) | 1.13 ms | 0.66 to 0.67 GiB |

The encoder and first token take 8.1 ms instead of 16.1 ms on B200 and 11.5 ms
instead of 19.4 ms on B300. On both GPUs the fp16 tokens of all 24 pages are
identical to the FP32 Transformers reference. The fp16 E2E case bounds the token
edit distance to that reference at 5% (measured 0) and checks the expected
text; the FP32 case still requires identical tokens.

## FP8 study (not shipped)

FP8 was measured with TensorRT 11.5 and is not offered: it changes the greedy
output enough to send several pages into repetition until the decode capacity,
and it does not make decoding faster.

The study quantized the original checkpoint while building (no FP8 checkpoint
exists): per-tensor weight scales (amax / 448) and static per-tensor activation
scales measured by greedy decoding of three synthetic pages with an fp16
calibration engine. It quantized the decoder projections: the self-attention
query, key, value and output, the cross-attention query and output, and `fc1`
and `fc2` of all 10 layers. The Swin encoder, the cross-attention key and value
projections, the embeddings and the vocabulary projection stayed fp16. Results
on the 24 pages above against the FP32 Transformers reference (token edit
distance over the longer sequence, mean over pages; repeating pages stop at the
4096-token capacity):

| Build | GPU | Decode per token | Bundle | Identical pages | Mean token edit | Repeating pages |
|---|---|---|---|---|---|---|
| fp16 (default) | B200 / B300 | 1.04 / 1.13 ms | 0.66 to 0.67 GiB | 24 / 24 | 0 | 0 |
| FP8, 8 projections, `fc2` FP32 Dequantize | B200 | 1.03 ms | 0.53 GiB | 0 | 0.24 | 7 |
| FP8, 8 projections, `fc2` FP32 Dequantize | B300 | 1.22 ms | 0.53 GiB | 1 | 0.31 | 8 |
| FP8, 8 projections, all FP32 Dequantize | B200 | 1.05 ms | 0.53 GiB | 1 | 0.21 | 5 |
| FP8, 6 attention projections | B300 | 1.16 ms | 0.61 GiB | 0 | 0.18 | 4 |

The repeating pages make the summed request time longer than with fp16, for
example 42.2 s against 23.9 s on B200. Activation scales calibrated on the 24
evaluation pages themselves did not help (all FP32 Dequantize, B200: no
identical page, mean edit 0.26, 6 repeating pages), so the loss comes from the
8-bit precision, not from the calibration pages. A decode step takes about 1 ms
in every build because it is bound by kernel launches rather than by reading
the weights, so smaller weights do not make it faster. With fp16 Dequantize,
TensorRT 11.5 gave non-finite logits at the first decode step whenever `fc1`
and `fc2` were FP8 together with another projection of the layers, although
each group alone was finite; FP32 Dequantize avoided it. NVFP4 was not built,
since it is lossier than FP8.
