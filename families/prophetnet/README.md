# ProphetNet

The ProphetNet family builds fp16 (default) or FP32 TensorRT encoder and decoder plans for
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
  --revision c5b84da76e7f132c85b5b361e508145eaf2c24cd --precision fp16 \
  --max-sequence-length 128 --output prophetnet.bundle
trtmc run prophetnet.bundle --runtime-root /opt/trtmc/lib \
  --prompt "The city opened a new library next to the railway station."
```

## Precision

The default build is fp16; `--precision fp32` builds the FP32 plans (TF32 off). In fp16 the
weights, activations, softmax and GELU use fp16, the layer-norm statistics stay FP32, and the
engine inputs and outputs stay FP32, so the runtime is the same for both. The fp16 plans use
builder optimization level 3.

Measured with TensorRT 11.5 on one 128-token CNN/DailyMail source with a fixed decode schedule
(encoder once, then 4 beams x 24 decoder calls with prefixes of 1 to 24 tokens):

| GPU | FP32 | fp16 | Speed-up | Bundle (FP32 / fp16) |
|---|---|---|---|---|
| B200 | 380 ms | 183 ms | 2.1x | 2,351 / 949 MB |
| B300 | 386 ms | 221 ms | 1.7x | 2,330 / 1,092 MB |

Quality on 64 held-out CNN/DailyMail test articles (128 source tokens, 24 new tokens, 4 beams):
the next-token distribution of the fp16 decoder stays close to the FP32 plans (mean KL 9e-5 on
B200 and 5e-5 on B300 over 1,150 decoder steps, top-1 agreement 99.8% and 99.7%, no non-finite
output). Beam search can swap near-tied candidates, so fp16 returns the same tokens as the
Transformers FP32 model for 78% (B200) and 84% (B300) of the articles; the FP32 plans match for
98%.
