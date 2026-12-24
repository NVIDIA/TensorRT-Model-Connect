# DeepSeek-VL 1.3B Chat

This family serves single-image `images_text_to_text` on one TensorRT device
with [deepseek-community/deepseek-vl-1.3b-chat](https://huggingface.co/deepseek-community/deepseek-vl-1.3b-chat)
at revision `aa84ba9a033b7201d3a0a2e871291f0bb9c27329`. Requests contain
one RGB image followed by an optional question. The model uses greedy decoding
and the checkpoint tokenizer's end-of-sentence token. Contexts up to 2,048
positions include all 576 image tokens, the prompt and the requested response.

The bundle uses SigLIP and Llama weights from the FP16 checkpoint. The strongly
typed graphs run the SigLIP, aligner and decoder projections as BF16 GEMMs
between FP32 activations; BF16 keeps the FP32 exponent range, so no projection
input or output can overflow. Cache arithmetic, normalization, attention,
gating, the patch embedding and the language-model head (logits) stay FP32.
The native pipeline gathers the original FP16 word embeddings separately from
the learned decoder output head.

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

## Precision and speed

TensorRT 11.5, batch 1, 1,024-position context; engines driven from Python like
the native pipeline (vision engine, one prefill call of the 627-row prompt,
then one decoder call per token). Request time is image encoding, prefill and
32 generated tokens. Quality is teacher-forced against Transformers FP32 along
32-token greedy answers to questions about 32 photos (1,024 scored positions).

| Build | GPU | Request ms | Decode ms/token | Prefill ms | Vision ms | KL to FP32 | Top-1 |
|---|---|---|---|---|---|---|---|
| FP32 projections (before) | B200 | 303.3 | 7.47 | 40.5 | 10.4 | < 1e-6 | 100% |
| BF16 projections | B200 | 142.2 | 3.66 | 8.5 | 2.7 | 9.3e-5 | 99.4% |
| FP32 projections (before) | B300 | 467.7 | 12.33 | 39.3 | 10.0 | < 1e-6 | 100% |
| BF16 projections | B300 | 150.0 | 3.60 | 8.3 | 2.6 | 9.5e-5 | 99.5% |

The decoder engine shrinks from 5.4 to 3.1 GiB and the vision engine from 1.16
to 0.58 GiB. Both E2E cases still match the Transformers FP32 tokens exactly.
