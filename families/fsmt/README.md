# FSMT English-to-German translation

This family builds [facebook/wmt19-en-de](https://huggingface.co/facebook/wmt19-en-de)
for `conditional_text_generation` with the TensorRT backend on one GPU.
It takes English text or pretokenized source IDs (including the source EOS).
The bundle holds the encoder and decoder plans, the separate source and target
tokenizer tables, and the generation limits. The decoder starts with EOS and
uses the checkpoint's beam count and length penalty. The generation settings
must explicitly provide the FSMT decoder start and forced stop IDs. The returned token IDs
contain the generated EOS and omit the decoder's start token.

```sh
python -m pip install -r families/fsmt/requirements.txt
trtmc run wmt19-en-de.bundle --prompt "The train arrives in Berlin at noon." --max-new-tokens 48
```

The builder reads the safetensors checkpoint and uses the checkpoint's learned
weights and saved position tables. Install ICU development headers to build the
native family. See [NOTICE](NOTICE) for the Moses tokenizer data provenance.

FP16 is the default precision; `--precision fp32` builds the original FP32
graph. In FP16 the projections, the attention matrix products, the embedding
tables and the output projection run in FP16, while LayerNorm, the activations,
softmax, the residual adds and the logits stay FP32, and all engine inputs and
outputs keep their FP32 or INT32 types.

## Quantization

`--quantization fp8` (with the default `--precision fp16`) builds FP8 e4m3 W8A8
projections: the q, k, v and output projections of the encoder self-attention,
the decoder self-attention and the decoder cross-attention, and fc1 and fc2 of
every layer (96 projections). No FP8 checkpoint of FSMT exists, so the FP32
checkpoint is quantized at build time: one per-tensor weight scale
`amax / 448`, and one static per-tensor input scale per projection read from
`fp8_activation_scales.json` (max over 256 newstest2018 sentences translated
by Transformers, see `calibrate_fp8_scales.py`). The Dequantize layers output
FP16; the embedding tables, the output projection, LayerNorm and softmax keep
the FP16 graph. The bundle layout and the runtime are unchanged.

Measured with TensorRT 11.5, batch 1, beam 5. Request time is the native SDK on
256 newstest2018 sentences (rows 2000 to 2255, up to 128 new tokens);
KL and top-1 are teacher forced against Transformers FP32 on 64 sentences
(1777 positions).

| Build | Request ms B200 / B300 | Bundle MiB B200 / B300 | KL mean | Top-1 | BLEU vs German, 256 sentences B200 / B300 |
|---|---|---|---|---|---|
| fp32 | 273 / 324 | 1205 / 1205 | 4e-10 | 100% | 39.83 / 39.83 |
| fp16 (default) | 168 / 231 (1.63x / 1.40x) | 609 / 691 | 9e-7 to 2.6e-6 | 99.9% | 39.89 / 39.75 |
| fp16 + FP8 | 171 / 227 (0.98x / 1.02x of fp16) | 393 / 475 | 2.4e-3 | 98.9% | 39.87 / 39.88 |

FP8 makes the bundle 31% to 35% smaller at the same request time. The
decoder reruns the whole output prefix every step, so a request is bound by
launch overhead more than by GEMM time. FP32 Dequantize inside the FP16 graph
gives wrong results on TensorRT 11.5, so it is not used.
