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

The builder requires PyTorch 2.6 or newer with restricted weights-only loading and the
SentencePiece 0.2.1 Python package. The native loader accepts identity tokenizer models
without precompiled normalization tables, including the published checkpoint. It rejects
compiled normalizer and denormalizer tables before invoking the system SentencePiece library.
Use the original Unigram model for the reference tokenizer. The generic fast
tokenizer conversion does not preserve its byte fallback and whitespace pieces.
