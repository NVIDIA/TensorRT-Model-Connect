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
