# Idefics2

This family targets `HuggingFaceM4/idefics2-8b` at revision
`2c42686c57fe21cf0348c9ce1077d094b72e7698` in FP32 using Transformers 5.3.0.
The native vision-language Task accepts one square RGB image with side 2..378,
inserts its image prefix, and generates greedy text within a 512-token capacity.
The published processor's four crops plus original image are preserved. Every
crop resizes to 378×378 with Pillow-compatible bilinear byte rounding and the
checkpoint's normalization. Other image geometries are explicitly rejected.

The family owns a SigLIP vision encoder, gated modality projection, three-layer
perceiver resampler, causal Mistral decoder, and native SentencePiece BPE.
Five vision calls produce the 320 image features. The text graph replaces image
placeholder embeddings and recomputes its causal prefix for each generated
token. The checkpoint's suppressed visual tokens and both EOS tokens are
preserved. TensorRT executes all neural network math; native orchestration
requires no Python, Torch, custom CUDA kernels, or sibling-family imports.

New bundles expose `images_text_to_text` v1.0 in C11 and C++17. Send one user
message containing an RGB image followed by the raw prompt. The Task accepts
contiguous HWC bytes in [0, 255] or FP32 values in [0, 1]. The family inserts
the image tokens and returns the generated suffix tokens and decoded text.
`max_new_tokens` defaults to 128 and shares the 512-token capacity with the
expanded prefix. The default stops at EOS 2 or 32002. Set `eos_token_id` to
either ID to stop on that ID alone. The original `vision_language_generation`
build selector and existing bundles remain usable through the native CLI.

Tests compare all small vision/perceiver boundaries and text logits against
unmodified upstream forwards at `5e-5` absolute and relative tolerance. Real
checkpoint tests require exact greedy token IDs and decoded text for a photo,
a checkerboard, a different prompt, repeat requests, rejection recovery, and
CLI execution. Native preprocessing and tokenizer fixtures have separate oracles.

Build `trtmc`, `trtmc_backend_trt`, `trtmc_model_idefics2`, `idefics2_e2e`,
`idefics2_tokenizer`, and `idefics2_preprocess`, then run
`pytest families/idefics2/tests --e2e-model idefics2 -q` with
`TRTMC_IDEFICS2_MODEL_DIR`, `TRTMC_RUNTIME_ROOT`, and `TRTMC_BINARY` set.
Quantization, mixed precision, sharding, chat templating, and dynamic KV caches
are outside this profile.
