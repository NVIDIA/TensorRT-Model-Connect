# GPTBigCode

This family serves [Tiny-StarCoder-Py](https://huggingface.co/bigcode/tiny_starcoder_py)
through `text_continuation` on one TensorRT GPU. It builds the unquantized FP32
safetensors checkpoint, in fp16 by default (`--precision fp32` builds the float32
engine, `--precision fp16 --quantization fp8` an FP8 engine). The default and
maximum engine context is 2,048 tokens.
The builder uses learned absolute positions and a one-head KV cache for
multi-query attention.

```bash
python -m tensorrt_model_connect build bigcode/tiny_starcoder_py \
  --output tiny-starcoder-py.bundle
trtmc run tiny-starcoder-py.bundle --prompt $'def print_hello_world():\n    ' \
  --max-new-tokens 12
```

The native tokenizer uses the checkpoint's literal special tokens, individual
digit splitting, and ByteLevel BPE. Prefixes may also be supplied as token IDs
through the existing Task API. FIM inputs use the checkpoint's literal markers.

The native family library requires compatible host ICU shared libraries
(`uc`, `i18n`, and their ICU data dependency). Install the runtime package
matching the build ABI (for example, `libicu74` for an Ubuntu 24.04 build).
Building from source also requires the ICU development package.

The premerge cases compare greedy continuation against eager Hugging Face
Transformers in FP32, including a full 2,048-token prefill and a request that fills the cache
through decode.
The tests exercise the CLI and both public SDKs.

## Precision

In fp16 the weights, the projections, GELU and the residual stream run in fp16;
the KV cache, the attention products and softmax, the layer-norm statistics and
the logits stay float32, so the runtime is the same for both precisions.
TensorRT 11.4, B200, fp32 -> fp16: prefill of 64 tokens 1.99
-> 0.87 ms, of 512 tokens 5.46 -> 2.03 ms, one decode step at 448 cached rows
1.22 -> 1.12 ms; plan 631 -> 390 MiB. On 32 held-out Python files
(codeparrot-clean-valid, 6,176 teacher-forced positions) the fp16 engine has
perplexity 2.6099 against 2.6101 for the float32 transformers model, top-1
agreement 99.9%, KL 5e-6, and 15 of 16 greedy 32-token continuations are
identical. The fp16 E2E cases bound the gap between the reference's top logit
and each generated token's logit at 1.0 (all generated tokens were the
reference's top token).

## FP8 quantization

`--precision fp16 --quantization fp8` quantizes the original checkpoint while
the engine is built; no FP8 weights are stored. Recipe (dense-LLM guideline,
ModelOpt and Edge-LLM public recipes, narrowed by measurement): `attn.c_proj`,
`mlp.c_fc` and `mlp.c_proj` of the 20 blocks W8A8 with FP8 e4m3 weights (one
scale per output row, `amax / 448`, floor 2^-24) and static per-tensor input
scales (`max(abs(input)) / 448` over 128 sequences of 2,048 tokens of Python
code, `calibrate_fp8_scales.py`, stored in `fp8_activation_scales.json`).
The fused query/key/value `attn.c_attn` stays fp16: in FP8 it chose a token
5.8 logits below the reference's top token after a full 2,048-row cache, and
the KL divergence on held-out code was 0.0047 instead of 0.0024. The
embeddings, norms, the float32 attention and KV cache and the LM head are not
quantized.

TensorRT 11.4, FP8 against fp16: prefill of 64 / 512 tokens 1.03x / 0.99x
(B200) and 1.04x / 0.97x (B300), one decode step at 64 / 448 cached rows
1.01x (B200) and 1.03x / 1.02x (B300); the plan is 292 MiB instead of 390 MiB
(B200) and 220 MiB instead of 318 MiB (B300). On the held-out Python code the
perplexity is 2.618 against 2.610 (fp16 and float32 reference), top-1
agreement 98.2%, KL 0.0024; no output is non-finite. The FP8 E2E cases bound
the logit gap at 1.5 (measured at most 0.19); with the activation scales
multiplied by 0.1 or 0.3 the gap reaches 9.5 to 11.5 and up to 15.
