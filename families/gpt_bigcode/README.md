# GPTBigCode

This family serves [Tiny-StarCoder-Py](https://huggingface.co/bigcode/tiny_starcoder_py)
through `text_continuation` on one TensorRT GPU. It builds the unquantized FP32
safetensors checkpoint. The default and maximum engine context is 2,048 tokens.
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
