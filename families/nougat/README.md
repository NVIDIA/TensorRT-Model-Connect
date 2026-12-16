# Nougat-base

The `nougat` family reads a single document-page image and returns the
checkpoint's decoded Markdown text through `images_text_to_text`. It supports
[facebook/nougat-base](https://huggingface.co/facebook/nougat-base) in FP32
with TensorRT, single-image batches and greedy decoding. The checkpoint is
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
