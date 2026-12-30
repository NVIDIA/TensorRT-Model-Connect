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

## Quantization

`--quantization fp8` quantizes the decoder while the engine is built (no FP8
checkpoint of this model is published; FP8 weights are never stored). The q, k,
v, o, gate, up and down projections of all 24 decoder layers become FP8 GEMMs
(W8A8, per-tensor weight scale `amax / 448`, static per-tensor activation
scales); the down projections of layers 1 and 23, whose inputs are more than
20 times the median of their kind, stay BF16, as do the SigLIP encoder, the
aligner, the embeddings, the norms and the language-model head. The activation
scales in `fp8_activation_scales.json` come from ModelOpt `FP8_DEFAULT_CFG`
max calibration (`calibrate_scales.py`, greedy answers to 128 questions about
128 photos); another checkpoint is refused. The default stays
`--quantization none`.

```bash
PYTHONPATH=core/builder:. python3 -m tensorrt_model_connect build \
  deepseek-community/deepseek-vl-1.3b-chat \
  --revision aa84ba9a033b7201d3a0a2e871291f0bb9c27329 \
  --precision fp16 --quantization fp8 --max-sequence-length 1024 --output deepseek-vl-fp8.bundle
```

Measured like the table above (TensorRT 11.5; 32 held-out photos, 1,024
teacher-forced positions):

| Build | GPU | Request ms | Decode ms/token | Prefill ms | Decoder GiB | KL to FP32 | Top-1 |
|---|---|---|---|---|---|---|---|
| Default | B200 | 142.2 | 3.66 | 8.5 | 3.09 | 9.3e-5 | 99.4% |
| FP8 | B200 | 123.3 | 3.06 | 7.7 | 1.96 | 4.1e-3 | 96.7% |
| Default | B300 | 150.0 | 3.60 | 8.3 | 3.09 | 9.5e-5 | 99.5% |
| FP8 | B300 | 129.3 | 2.96 | 7.7 | 1.96 | 4.1e-3 | 96.7% |

FP8 makes a request 1.15x faster on B200 and 1.16x on B300 and the decoder
engine 37% smaller. No output was non-finite, and both E2E answers are
unchanged. The FP8 E2E cases check the expected word and the teacher-forced KL
of the bundle's engines to Transformers FP32 on a 48-token image description.
