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

## Quantization

FP8 and NVFP4 are not used, and no quantized engine was built or measured on
GPU for this family. The family builds fp32 only, and the FP8 recipes in this
repository run on an fp16 graph, so an fp16 build would come first.

- `squeezebert/squeezebert-uncased` has about 51M weights (103 MB in the FP16
  checkpoint): about 24M in the token and position embeddings, which are
  gathers, and about 26.5M in the 12 encoder layers (width 768).
- The query, key, value, intermediate and output projections are 1 x 1
  convolutions with 4 groups; only the post-attention projection is a dense
  1 x 1 convolution. Each group is a GEMM with at most 128 rows (the built
  window) and 192 input or output channels. At 128 tokens the encoder is about
  3.4 G multiply-adds, three quarters of it in the grouped convolutions.
- The closest measured precedent is `bert`: FP8 on the fp16 graph of BERT-base
  (dense projections, 12 layers, width 768) is 1.04x to 1.07x faster than
  fp16 at 512 tokens. SqueezeBERT has a quarter of the window and split
  projections, so less of its time is in large GEMMs.
- NVFP4: TensorRT has no FP4 convolution, and 4-bit weights could save at most
  the weight-read time (about 53 MB in fp16, about 0.007 ms at about 8 TB/s).
