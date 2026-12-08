# Olmo 3

This family runs [allenai/Olmo-3-7B-Instruct](https://huggingface.co/allenai/Olmo-3-7B-Instruct)
through the `text_continuation` Task on one TensorRT GPU. The default precision
is BF16. The runtime accepts raw text, token IDs, or single-turn chat without tools.

The decoder uses full-width Q/K RMS normalization, post-attention and
post-MLP RMS normalization, and YaRN rotary embeddings. Each attention layer
uses the checkpoint's full or sliding causal mask. One engine serves chunked
prefill and single-token decode. The configured sequence capacity includes the
prompt and generated tokens.

The native tokenizer implements the checkpoint's Split and ByteLevel BPE
pipeline. Its character ranges and contraction folds come from [Unicode
16.0.0](https://www.unicode.org/Public/16.0.0/ucd/) under the accompanying
Unicode license. To regenerate them, place `UnicodeData.txt` and
`CaseFolding.txt` from that release in one directory and run:

```sh
python families/olmo3/tests/test_unicode_tables.py <ucd-directory> families/olmo3/runtime/unicode_tables.h
clang-format -i families/olmo3/runtime/unicode_tables.h
```


Run the pinned checkpoint cases with `pytest families/olmo3/tests/test_e2e.py
--e2e-model olmo3` after staging the Hugging Face snapshot and building
`trtmc`, `trtmc_backend_trt`, and `trtmc_model_olmo3`.
