# UDOP

The UDOP family builds [microsoft/udop-large](https://huggingface.co/microsoft/udop-large)
as a single-device bf16 (the default) or FP32 TensorRT bundle for the
`images_text_to_text` Task. It
runs greedy document question answering with one document image per request.

UDOP uses recognized words and their layout alongside the image. Supply an
external OCR result in reading order as `ocr_words_json`, an array of
`[word, [left, top, right, bottom]]` entries. Scale x coordinates by the image width and y coordinates by the image height,
then express each coordinate as an integer from 0 to 1000. The end-to-end tests use
the same external-OCR path in Transformers.

```bash
trtmc build microsoft/udop-large --family udop --output udop.bundle
trtmc run udop.bundle --image form.png --prompt 'Question answering. What is the date?' \
  --set 'ocr_words_json=[["DATE:",[50,50,200,100]],["9/30/92",[230,50,360,100]]]'
```

Pass the same string via Task `Config` in the C or C++ SDK. The encoder accepts
up to 512 text tokens including separators and rejects longer requests. Set the
bundle's decoder capacity with `--max-sequence-length` (default 64, maximum 512).
Use `--set max_new_tokens=N` or the SDK Task config to lower it for one request.

The FP32 E2E cases must generate the FP32 Transformers model's greedy tokens exactly.
A manifest with `logit_margin` (bf16) instead requires every generated token to be within
that margin of the FP32 model's largest logit given the same inputs and the bundle's own
earlier tokens; every case must still answer with the document text.

## Precision

The default bf16 build runs weights, activations, the attention products, bias and Softmax
in bf16; the RMS-norm statistics and every engine input and output stay FP32, so the runtime
and `runtime.json` are the same for both precisions. `--precision fp32` keeps the FP32
engines. The attention runs in bf16 because TensorRT 11.5 fails to build the bf16 encoder
attention with an FP32 bias and Softmax.

TensorRT 11.5, decoder capacity 64, bf16 against FP32 (B200 / B300): encoder
1.52 / 1.42 ms instead of 14.9 / 14.4 ms (9.8x / 10.2x), decoder step 1.45 / 1.38 ms
instead of 1.46 / 1.35 ms (1.01x / 0.98x), the GPU time of an 8-token answer (encoder and
8 decoder steps) 13.1 / 12.5 ms instead of 26.6 / 25.2 ms (2.0x / 2.0x); the plans take
1.5 GiB instead of 2.9 GiB. Against the
FP32 Transformers model on 40 held-out rendered forms (168 teacher-forced decoder steps)
KL is 3.4e-4, top-1 agreement 99.4%, 39 of 40 greedy answers are identical, and no logit
is non-finite.

## FP8 quantization

`--precision bf16 --quantization fp8` quantizes the original checkpoint while the engines
are built; no FP8 weights are stored. Recipe (ModelOpt MLP-only recipe for dense text
models; no official FP8 checkpoint exists): the MLP (`wi`, `wo`) of the 24 encoder and 24
decoder layers (96 projections) W8A8 with FP8 e4m3 weights (one scale per output row,
`amax / 448`, floor 2^-24) and static per-tensor input scales (`max(abs(input)) / 448` over
48 rendered pages of cnn_dailymail articles and labeled forms and the model's own greedy
outputs, `calibrate_fp8_scales.py`, stored in `fp8_activation_scales.json`). The attention
projections, the embedding and tied LM head, the patch embedding, norms, attention products
and Softmax stay bf16: quantizing all 384 projections raised the KL from 0.0017 to 0.0025
with no further speedup.

TensorRT 11.5, decoder capacity 64, FP8 against bf16 (B200 / B300): encoder 1.41 / 1.31 ms
(1.07x / 1.08x), decoder step 1.42 / 1.38 ms (1.02x / 0.99x), GPU time of an 8-token answer
12.8 / 12.4 ms (1.03x / 1.00x); the plans take 1.15 GiB instead of 1.52 GiB. On the 40
held-out forms KL against the FP32 model is 0.0017 (bf16: 3.4e-4), top-1 agreement 99.4%
(bf16: 99.4%), 39 of 40 greedy answers match the FP32 model, and no logit is non-finite.
The one-token decoder step does not get faster with FP8 weights, so FP8 mainly shrinks the
plans. The FP8 E2E cases (the two questions and two phone numbers, which change first when
the activation scales are too small) bound the greedy logit gap (1.0, measured 0); with the
activation scales multiplied by 0.1 or 0.3 they fail.
