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

## FP8 quantization study (not shipped)

FP8 is not offered: even the narrowest useful recipe changes the generated text too often, and
the full recipe does not run correctly in TensorRT 11.5.

Recipe tried (no FP8 checkpoint exists, so the build quantized the original weights): W8A8 with
one weight scale per projection (`max(abs(weight)) / 448`) and one static activation scale per
projection input, from the largest input value over 128 CNN/DailyMail validation articles run
through the Transformers model with 4-beam generation. Projections: query, key, value, attention
output, relative-position, and both feed-forward linears of all encoder and decoder layers.
Embeddings, layer norms, the attention matmuls and the output logits stayed fp16. No projection
was an outlier (largest input scale at most 2.8x the median of its kind). Baseline: the fp16
default build. Same fixed decode schedule and test articles as the table above.

| Variant | B200 time | B300 time | Top-1 vs FP32 plans | Same tokens as Transformers |
|---|---|---|---|---|
| fp16 default | 183 ms | 221 ms | 99.8% | 78% (B200) / 84% (B300) |
| All projections, fp16 Dequantize | - | - | non-finite logits | - |
| All projections, FP32 Dequantize | 213 ms | 299 ms | 17% | 0% |
| All but attention output (B200) | 153 ms | non-finite on B300 | 93% (KL 0.034) | 22% |
| Encoder feed-forward only | 186 ms | 228 ms | 96% (KL 0.013) | 39% (B200) / 38% (B300) |

The loss is inherent to FP8 for this model: a PyTorch simulation with the same scales keeps the
Transformers tokens for only 16% of the articles with all projections and 36% with the encoder
feed-forward layers alone. The 1.2x speed-up appears only with the decoder projections
quantized, where the quality is worst. The non-finite decoder output was not reduced to a
standalone case: an FP8 GEMM and an FP8 feed-forward block alone are correct at 1 to 128 rows.
NVFP4 was not measured because it is lossier than FP8.
