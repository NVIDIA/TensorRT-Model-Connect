# UDOP

The UDOP family builds [microsoft/udop-large](https://huggingface.co/microsoft/udop-large)
as a single-device FP32 TensorRT bundle for the `images_text_to_text` Task. It
runs greedy document question answering with one document image per request.

UDOP uses recognized words and their layout alongside the image. Supply an
external OCR result in reading order as `ocr_words_json`, an array of
`[word, [left, top, right, bottom]]` entries. Scale x coordinates by the image width and y coordinates by the image height,
then express each coordinate as an integer from 0 to 1000. The end-to-end tests use
the same external-OCR path in Transformers.

```bash
trtmc build microsoft/udop-large --family udop --output udop.bundle --precision fp32
trtmc run udop.bundle --image form.png --prompt 'Question answering. What is the date?' \
  --set 'ocr_words_json=[["DATE:",[50,50,200,100]],["9/30/92",[230,50,360,100]]]'
```

Pass the same string via Task `Config` in the C or C++ SDK. The encoder accepts
up to 512 text tokens including separators and rejects longer requests. Set the
bundle's decoder capacity with `--max-sequence-length` (default 64, maximum 512).
Use `--set max_new_tokens=N` or the SDK Task config to lower it for one request.
