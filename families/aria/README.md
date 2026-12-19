# Aria Family

Self-contained TensorRT-Model-Connect family for [rhymes-ai/Aria](https://huggingface.co/rhymes-ai/Aria) (`AriaForConditionalGeneration`), serving `images_text_to_text`.

## Architecture

- **Vision + Projector engine (`vision.plan`)**: `Idefics3VisionModel` (27-layer ViT, patch size 14, 980x980 or 490x490 padded input with patch attention mask and bucketized 2D position embeddings) followed by `AriaProjector` (cross-attention resampler mapping 4900 patches to 256 visual tokens or 1225 patches to 128 visual tokens, plus two-layer GELU MLP).
- **Language decoder engine (`decoder.plan`)**: single-token `AriaTextForCausalLM` (28-layer RoPE self-attention + Mixture-of-Experts with 64 routed top-6 SwiGLU experts and 2 shared SwiGLU experts, BF16 default or FP32).
- **Native runtime (`trtmc_model_aria`)**: Pillow-matched bicubic image preprocessing, bucketized vision position IDs, SentencePiece BPE tokenizer with Aho-Corasick added-token matching, Aria chat template formatting, KV-cache management, and sampling through `IImagesTextToText`.

## Test Assets

See [`ASSET_LICENSES.md`](../../ASSET_LICENSES.md) for the provenance and license of `tests/data/test_img.png`.
