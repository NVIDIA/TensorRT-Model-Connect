# Qwen4-35B-A3B-FP8

This family builds the original 128×128 block E4M3 checkpoint with BF16
activations on one GPU. The routed expert weights remain packed in the
TensorRT engine constants. The packed PLE table stays in the bundle and
only selected lexical rows are read at runtime.

```bash
python -m tensorrt_model_connect build Qwen/Qwen4-35B-A3B-FP8 \
  --revision 4d35041fcd017a5608bd83bb65388757919d029c \
  --precision bf16 --quantization fp8 --task vision_language_generation \
  --max-sequence-length 256 --output qwen4-fp8.bundle
trtmc run qwen4-fp8.bundle --prompt "What is the capital of France?" \
  --use-chat-template true --enable-thinking false --temperature 0 --max-new-tokens 8
```

The builder accepts batch size one and a sequence capacity from 4 to 4096
in multiples of four. It runs ordinary autoregressive decoding. The model's
speculative MTP head is outside this path.

The reference generator in `tests/reference.py` uses Transformers 5.26.0
and the same immutable FP8 snapshot as the native tests. Both implementations
read the manifest's OCR PNG. See [asset licenses](../../ASSET_LICENSES.md).
