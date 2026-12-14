# ProphetNet

The ProphetNet family builds FP32 TensorRT encoder and decoder plans for
[microsoft/prophetnet-large-uncased](https://huggingface.co/microsoft/prophetnet-large-uncased).
It supports single-GPU, batch-one conditional text generation with text or
token IDs through the existing task API.

The decoder recomputes the causal main stream for each prefix and evaluates
the last position of the first prediction stream. The latter supplies the
next-token logits. The generation defaults follow the checkpoint's four-beam
search, length penalty of two, early stopping, and trigram block. Set
`max_new_tokens` to change the response cap or `num_beams` to select one to
four beams. The default response cap is 141 new tokens, bounded by the
bundle's maximum sequence length. Source text uses the checkpoint's uncased WordPiece vocabulary.

```sh
python -m tensorrt_model_connect build microsoft/prophetnet-large-uncased \
  --revision c5b84da76e7f132c85b5b361e508145eaf2c24cd --precision fp32 \
  --max-sequence-length 128 --output prophetnet.bundle
trtmc run prophetnet.bundle --runtime-root /opt/trtmc/lib \
  --prompt "The city opened a new library next to the railway station."
```
