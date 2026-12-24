# DeepSeek-VL Hybrid

This family implements single-image greedy text generation for
[deepseek-community/deepseek-vl-7b-chat](https://huggingface.co/deepseek-community/deepseek-vl-7b-chat)
through `images_text_to_text`. Build from the three FP16 safetensors shards
with the TensorRT backend. The vision engine fuses the 384-pixel SigLIP and
1024-pixel SAM features. The decoder uses the separately stored Llama output head.

```bash
trtmc build deepseek-community/deepseek-vl-7b-chat --precision fp16 \
  --max-sequence-length 672 --output deepseek-vl-7b-chat.bundle
trtmc run deepseek-vl-7b-chat.bundle --image families/deepseek_vl_hybrid/tests/data/stop-sign.png \
  --prompt "Read the word on the sign. Answer with only the word." --max-new-tokens 8
```

The precision setting identifies FP16 checkpoint weights. The strongly typed
graphs run the decoder, SAM, SigLIP and aligner projections as BF16 GEMMs
between FP32 activations; BF16 keeps the FP32 exponent range, so no projection
input or output can overflow. Attention, normalization, residuals, the
convolutions and the language-model head (logits) stay FP32.
The runtime accepts one user message with an RGB image followed by optional text, uses batch size one
and stops at the tokenizer's chat EOS. Bundle capacity is 640 to 2048 tokens
including the 576 image tokens and the chat prompt. PNG fixture
licenses are recorded in [ASSET_LICENSES.md](../../ASSET_LICENSES.md).

## Precision and speed

TensorRT 11.5, batch 1, 1,024-position context; engines driven from Python like
the native pipeline (vision engine, one prefill call of the 627-row prompt,
then one decoder call per token). Request time is image encoding, prefill and
32 generated tokens. Quality is teacher-forced against Transformers FP32 along
32-token greedy answers to questions about 32 photos (1,024 scored positions).

| Build | GPU | Request ms | Decode ms/token | Prefill ms | Vision ms | KL to FP32 | Top-1 |
|---|---|---|---|---|---|---|---|
| FP32 projections (before) | B200 | 959.9 | 23.13 | 169.7 | 37.6 | < 1e-6 | 100% |
| BF16 projections | B200 | 277.9 | 7.24 | 18.8 | 14.7 | 1.7e-4 | 99.5% |
| FP32 projections (before) | B300 | 1444.0 | 38.61 | 150.1 | 35.9 | < 1e-6 | 100% |
| BF16 projections | B300 | 246.5 | 6.14 | 17.4 | 14.3 | 1.7e-4 | 99.6% |

The decoder engine shrinks from 24.2 to 12.9 GiB and the vision engine from
1.60 to 0.84 GiB. Both E2E cases still match the Transformers FP32 tokens
exactly.
