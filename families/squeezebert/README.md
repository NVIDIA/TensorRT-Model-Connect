# SqueezeBERT

This family builds the [SqueezeBERT uncased checkpoint](https://huggingface.co/squeezebert/squeezebert-uncased)
for one TensorRT GPU. Its tasks are `text_to_token_features` (default) and
`text_to_pooled_features`. Token features are the final hidden state for
each unpadded position. Pooled features are the trained dense/tanh transform
of the first token. Weights are read from the original FP16 checkpoint and
computation and outputs are FP32.

```bash
python -m tensorrt_model_connect build squeezebert/squeezebert-uncased \
  --task text_to_token_features --precision fp32 --max-sequence-length 128 \
  -o squeezebert.bundle
trtmc encode squeezebert.bundle --runtime-root /opt/trtmc/lib \
  --task text_to_token_features --text "The train crosses the valley."
```

The runtime accepts uncased WordPiece text or caller-provided token IDs.
Text is framed with CLS and SEP and truncated to the built window. A direct
token-ID request supplies its own framing and must fit the same window.
The upstream model card declares a BSD license for the checkpoint, which is
fetched separately.

Building the original `pytorch_model.bin` requires PyTorch 2.6 or newer for
`weights_only` loading. The native runtime uses ICU's Unicode support.
