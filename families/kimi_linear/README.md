# Kimi Linear (`kimi_linear`)

The `kimi_linear` family implements greedy `text_continuation` for
[`moonshotai/Kimi-Linear-48B-A3B-Instruct`](https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Instruct)
(27 layers: 20 Kimi Delta Attention layers with FP32 recurrent state, 7 MLA layers with a fixed KV
cache; a dense MLP in layer 0 and 256 routed experts, top 8, plus one shared expert in the other
layers). It uses one GPU and batch size one. The bundle has an embedding engine, one FP16 engine
per layer and an output projection engine; routed expert weights are FP16 constants that each
layer gathers by the router's expert IDs.

## Supported variants

| Precision | Quantization | Task | Status |
| --- | --- | --- | --- |
| `fp16` (default) | none | `text_continuation` | `supported` |

## Quantization

FP8 is not shipped: `--quantization` accepts only `none`. There is no ModelOpt FP8 or NVFP4
checkpoint of this model (the published FP8 and NVFP4 files are compressed-tensors exports). A
self-quantized FP8 build was measured with TensorRT 11.5 on the fp16 build: W8A8 with a
per-tensor weight scale `amax / 448` and a static per-tensor input scale (the largest input of
each projection in the BF16 Transformers model on 192 WikiText-2 and cnn_dailymail train texts,
93,920 tokens, divided by 448). Decode is one token step through every engine, cache rows 64 to
112, `max_sequence_length` 256, median of 3 x 48 steps; quality is teacher-forced over 4064
held-out tokens (16 WikiText-2 test windows and 16 cnn_dailymail test articles, 128 tokens each)
against Transformers BF16.

| Build | Decode B200 / B300 | Plans | KL mean / p99 | Top-1 | Perplexity |
|---|---|---|---|---|---|
| fp16 (default) | 6.02 / 5.72 ms | 91.5 GiB | 0.0033 / 0.029 | 97.2% | 11.66 |
| FP8 KDA q, k, v projections | 5.84 / 5.62 ms | 91.0 GiB | 0.0057 / 0.053 | 96.4% | 11.64 |
| FP8 all attention projections, shared expert and layer-0 MLP | 5.91 / 5.63 ms | 90.4 GiB | 7.3 / 15 | 2.6% | 9910 |
| Same, plus the KDA gate projections | 6.32 ms (B200) | 90.4 GiB | 7.3 / 15 | 2.4% | 9950 |

Transformers FP16 against BF16 on the same tokens: KL 0.0034, top-1 97.0%.

- A decode step is not bound by weight bytes: the fp16 step reads about 7 GB of weights (about
  1 ms at B200 memory bandwidth), but each of the 27 layer engines takes about 0.2 ms. FP8 on the
  KDA q, k and v projections (FP32 weights in the fp16 build) removes 1.7 GB of reads and saves
  2 to 3% of the step.
- About 95% of the plan bytes are routed experts. TensorRT 11.5 refuses Gather on FP8 and FP4
  constants, so the routed experts stay FP16 and FP8 removes only 1% of the plan bytes. The same
  limit rules out NVFP4 experts, so NVFP4 was not measured.
- With static per-tensor scales on the MLA, output, shared-expert and layer-0 MLP projections the
  model breaks (top-1 2.6%), although each projection alone has a 3.7% relative error on random
  inputs; the shared-expert down projection, for example, has an input range of 524.
