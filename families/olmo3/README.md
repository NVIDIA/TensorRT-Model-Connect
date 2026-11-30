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
pipeline. Its Unicode 16.0.0 category tables are adapted from Laguna, whose
checked-in generator derives them from the Unicode Character Database. The
accompanying Unicode license governs the tables.

Run the pinned checkpoint cases with `pytest families/olmo3/tests/test_e2e.py
--e2e-model olmo3` after staging the Hugging Face snapshot and building
`trtmc`, `trtmc_backend_trt`, and `trtmc_model_olmo3`.
