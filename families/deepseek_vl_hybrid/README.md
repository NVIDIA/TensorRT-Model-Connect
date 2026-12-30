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

## Quantization

`--quantization fp8` quantizes the decoder while the engine is built (no FP8
checkpoint of this model is published; FP8 weights are never stored). The q, k,
v, o, gate, up and down projections of all 30 decoder layers become FP8 GEMMs
(W8A8, per-tensor weight scale `amax / 448`, static per-tensor activation
scales); the down projections of layers 1 and 27, whose inputs are more than
20 times the median of their kind, stay BF16, as do the SAM and SigLIP
encoders, the aligner, the embeddings, the norms and the language-model head.
The activation scales in `fp8_activation_scales.json` come from ModelOpt
`FP8_DEFAULT_CFG` max calibration (`calibrate_scales.py`, greedy answers to 128
questions about 128 photos); another checkpoint is refused. The default stays
`--quantization none`.

```bash
trtmc build deepseek-community/deepseek-vl-7b-chat --precision fp16 --quantization fp8 \
  --max-sequence-length 1024 --output deepseek-vl-7b-chat-fp8.bundle
```

Measured like the table above (TensorRT 11.5; 32 held-out photos, 1,024
teacher-forced positions):

| Build | GPU | Request ms | Decode ms/token | Prefill ms | Decoder GiB | KL to FP32 | Top-1 |
|---|---|---|---|---|---|---|---|
| Default | B200 | 277.9 | 7.24 | 18.8 | 12.9 | 1.7e-4 | 99.5% |
| FP8 | B200 | 210.7 | 5.21 | 15.4 | 7.3 | 8.0e-3 | 96.4% |
| Default | B300 | 246.5 | 6.14 | 17.4 | 12.9 | 1.7e-4 | 99.6% |
| FP8 | B300 | 211.5 | 4.98 | 15.0 | 7.3 | 8.0e-3 | 96.4% |

FP8 makes a request 1.32x faster on B200 and 1.17x on B300 and the decoder
engine 43% smaller. No output was non-finite, and both E2E answers are
unchanged. The FP8 E2E cases check the expected answer and the teacher-forced
KL of the bundle's engines to Transformers FP32 on a 48-token image
description.

NVFP4 was measured and is not shipped: its loss is 6 to 9 times the FP8 loss
(the rule allows about 2 times) and it is not faster than FP8, because a
decode step at batch 1 is not bound by the weight reads of this decoder.
Same measurement, NVFP4 weights quantized at build time and activation scales
`amax / (6 * 448)` from the same calibration:

| NVFP4 projections (rest FP8) | B200 request ms | B300 request ms | Decoder GiB | KL to FP32 | Top-1 |
|---|---|---|---|---|---|
| All seven, all layers | 212.0 | 224.2 | 4.9 | 7.2e-2 | 89.3% |
| Gate, up and down, all layers | 210.1 | 219.2 | 5.7 | 5.5e-2 | 91.5% |
| Gate, up and down, layers 2 to 27 | 210.9 | not run | 5.9 | 5.1e-2 | 90.7% |
