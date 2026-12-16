# DeepSeek-VL 1.3B Chat

This family serves single-image `images_text_to_text` on one TensorRT device
with [deepseek-community/deepseek-vl-1.3b-chat](https://huggingface.co/deepseek-community/deepseek-vl-1.3b-chat)
at revision `aa84ba9a033b7201d3a0a2e871291f0bb9c27329`. Requests contain
one RGB image followed by an optional question. The model uses greedy decoding
and the checkpoint tokenizer's end-of-sentence token. Contexts up to 2,048
positions include all 576 image tokens, the prompt and the requested response.

The bundle uses SigLIP and Llama weights from the FP16 checkpoint. The strongly
typed graphs promote projection and cache arithmetic, normalization, attention,
gating and logits to FP32. The native pipeline gathers the original FP16 word
embeddings separately from the learned decoder output head.

```bash
PYTHONPATH=core/builder:. python3 -m tensorrt_model_connect build \
  deepseek-community/deepseek-vl-1.3b-chat \
  --revision aa84ba9a033b7201d3a0a2e871291f0bb9c27329 \
  --precision fp16 --max-sequence-length 1024 --output deepseek-vl.bundle

build/trtmc run deepseek-vl.bundle --runtime-root build \
  --image families/deepseek_vl/tests/data/park-sign.png \
  --prompt "What is the word on the sign? Answer with just the word." \
  --max-new-tokens 8 --temperature 0
```

The family E2E compares the native CLI's tokens and decoded output with the
pinned Transformers model on an OCR case and a color question. It also compares
native image preprocessing and prompt tokenization with the checkpoint's
processor. Fixture provenance is in [ASSET_LICENSES.md](../../ASSET_LICENSES.md).
