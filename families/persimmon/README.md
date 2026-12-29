# Persimmon

This family builds [Persimmon-8B-Base](https://huggingface.co/adept/persimmon-8b-base)
from its original sharded BF16 checkpoint at revision
`94dc4e0bb7eeb26ec521eb3f78c36c91f6fe866b`. It provides greedy
`text_continuation` on one TensorRT GPU. Text input uses the published
SentencePiece tokenizer and prepends the checkpoint's BOS token. Token ID
input uses the sequence supplied by the caller. The native runtime gathers
input embeddings on the host and maintains the key-value cache on the device.

```sh
python -m tensorrt_model_connect build adept/persimmon-8b-base \
  --revision 94dc4e0bb7eeb26ec521eb3f78c36c91f6fe866b \
  --output persimmon.bundle
trtmc run persimmon.bundle --runtime-root /opt/trtmc/lib \
  --prompt "The capital of France is" --max-new-tokens 2
```

The decoder projections run as BF16 GEMMs. The norms, RoPE, attention scores and
probabilities, the squared ReLU, the residual sum and the output head run in FP32;
the FP32 head keeps near-tied logits in order for the greedy argmax.

The builder requires PyTorch 2.6 or newer with restricted weights-only loading and the
SentencePiece 0.2.1 Python package. The runtime links the system SentencePiece 0.2.0
library. The native loader supports the published checkpoint's identity normalization
and rejects precompiled normalizer and denormalizer tables before handing a model to
that library.
Use the original Unigram model for the reference tokenizer. The generic fast
tokenizer conversion does not preserve its byte fallback and whitespace pieces.

## Quantization

`quantization="fp8"` (BF16 precision; the default stays `none`) quantizes the original
BF16 checkpoint while the engine is built (`quantization.py`); FP8 weights are never
stored. No FP8 or NVFP4 checkpoint of this model is published.

| Part | Precision |
|---|---|
| fused query/key/value, attention output and both MLP projections of the 36 layers | FP8 W8A8: weight scale `amax / 448`, static input scale, BF16 output, bias added after the GEMM |
| embedding, layer norms, QK norms, attention, squared ReLU, output head | unchanged |

The input scales in `fp8_activation_scales.json` come from ModelOpt `FP8_DEFAULT_CFG`
over 192 samples of the Nemotron post-training set v1 (code, math and STEM, at most 1024
tokens each, `calibrate_scales.py`); no scale is above 20 times the median of its kind.
The file is keyed by the decoder config and the first values of the final norm weight;
other checkpoints raise.

TensorRT 11.5, 4096-token context, a 512-token prompt and 128 generated tokens through
`trtmc run` (median of 4 runs):

| GPU | Decode BF16 / FP8 | Prompt (512 tokens) | Engine |
|---|---|---|---|
| B200 | 54.7 / 58.1 tokens/s (1.06x) | 128 / 128 ms | 17.5 / 10.8 GiB |
| B300 | 54.7 / 58.8 tokens/s (1.08x) | 133 / 137 ms | 17.5 / 10.8 GiB |

Against Transformers FP32 on 32 WikiText-2 test articles (6144 teacher-forced tokens
after a 64-token prompt), the FP8 engine has a mean KL divergence of 0.0059 and 95.8%
top-1 agreement on B200 and B300 (BF16 engine: 0.0003 and 99.2%); the perplexity is 9.374
against 9.314 for the BF16 engine and 9.311 for Transformers. A random-token prompt and a
repeated-text prompt decoded until the 4096-token cache is full give no non-finite logit
on B200 and B300.

The FP8 E2E cases (`tests/manifests/persimmon-8b-base-fp8.json`) require the expected
answer, every native token within 4.0 logits of the FP32 Transformers top logit, and a
mean KL divergence of the engine below 0.02 along a 96-token teacher-forced
continuation (FP8: 0.006 and 0.003 on B200 and B300; activation scales times 0.3: 0.14 to 0.20; times 0.1: 9 to
11, wrong answers).

NVFP4 (block 16, `add_dynamic_quantize`, input scale = FP8 input scale / 6) for the two
MLP projections, with FP8 elsewhere, was measured on B200 and B300 and is not offered:
the engine is 8.8 GiB but decode is 0.97x to 0.99x of FP8 and the KL divergence is 0.028 (4.8
times FP8).
