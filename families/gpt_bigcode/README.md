# GPTBigCode

This family serves [Tiny-StarCoder-Py](https://huggingface.co/bigcode/tiny_starcoder_py)
through `text_continuation` on one TensorRT GPU. It builds the unquantized FP32
safetensors checkpoint, in fp16 by default (`--precision fp32` builds the float32
engine). The default and maximum engine context is 2,048 tokens.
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
