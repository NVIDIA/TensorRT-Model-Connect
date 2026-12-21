# GraniteMoE

This family implements the `text_continuation` Task for
[Granite-3.1-3B-A800M-Instruct](https://huggingface.co/ibm-granite/granite-3.1-3b-a800m-instruct).
It accepts a formatted text prefix or token IDs. For conversational prompts, render the
checkpoint's chat template before passing the prefix to the task.

Build a single-GPU TensorRT bundle with BF16 storage (default) or FP32 storage. The bundle
uses a dual-profile decoder with chunked prefill and an append-only KV cache. The build's
`max_sequence_length` bounds the combined prompt and generated sequence. The reference tests
pin the checkpoint and compare the CLI continuation with greedy Transformers generation.

A BF16 build runs the q, k, v and o projections, the expert projections and the output head
as BF16 GEMMs with FP32 accumulation, as Transformers BF16 does. The router, the attention
scores and weighted sums, RoPE and the norms stay FP32. An FP32 build runs every product in FP32.

## FP8 quantization

`quantization="fp8"` (BF16 builds; the default stays `none`) quantizes the original checkpoint while the engine is
built (`quantization.py`); FP8 weights are never stored. No FP8 or NVFP4 checkpoint of this model exists.

| Part | Precision |
|---|---|
| packed expert gate/up and down projections (90% of the weights) | FP8 W8A8: one weight scale `amax / 448` per packed weight, static input scale |
| expert down projection of layers 3, 30 and 31 (input scale 29 to 43 times the median of its kind) | BF16 |
| q, k, v and o projections, router, embedding and tied head, norms, attention core | build precision |

The input scales in `fp8_activation_scales.json` are `max(abs(input)) / 448` (the ModelOpt `FP8_DEFAULT_CFG`
statistic) over 384 Nemotron post-training chat, code, math and STEM conversations and 128 cnn_dailymail articles,
at most 1024 tokens each; an expert projection sees only the tokens routed to it (`calibrate_scales.py`,
Transformers 5.2.0). The file is keyed by the config and the first values of the final norm weight; other
checkpoints raise. The attention projections stay BF16: in FP8 they double the KL below (0.011 -> 0.025) with no
measurable speed gain. One weight scale per expert needs a per-axis Dequantize of the packed weight, which makes
the decode step slower than BF16 on TensorRT 11.4 (8.5 against 6.5 ms on B200).

TensorRT 11.4, 4096-row cache, 128-row prefill chunks, decode step under a CUDA graph at cache row 600, a request
of a 512-token prompt and 128 decode steps (medians of 5 interleaved rounds):

| GPU | Decode BF16 / FP8 | Prefill chunk | Request | Plan |
|---|---|---|---|---|
| B200 | 6.30 / 5.92 ms (1.06x) | 13.83 / 13.23 ms (1.05x) | 1000 / 954 ms (1.05x) | 6.3 / 3.6 GiB |
| B300 | 6.08 / 5.74 ms (1.06x) | 13.32 / 12.77 ms (1.04x) | 965 / 921 ms (1.05x) | 6.3 / 3.6 GiB |

Teacher-forced on 40 held-out conversations and articles (9,539 tokens, none used for calibration) against
Transformers BF16, the FP8 bundle has a mean KL of 0.0113 to 0.0117 and 95.8% top-1 agreement (BF16 bundle: 0.0042
and 97.6 to 97.7%); the perplexity of the reference answers is 6.183 (BF16 bundle 6.166). No non-finite logit
occurred in these runs or in a random-token and a repeated-text prompt decoded until the cache was full.

NVFP4 (block 16, `add_dynamic_quantize`, input scale = FP8 input scale / 6) for the expert projections was
measured on B200 and B300 and is not used: the decode step is 1.04x faster than FP8 at 6.2 to 6.4 times the FP8
KL (0.072, top-1 88.9%).

The byte-level tokenizer uses Unicode 16.0.0 general categories from the
[Unicode Character Database](https://www.unicode.org/Public/16.0.0/ucd/UnicodeData.txt).
The generator is `tools/generate_unicode_tables.py`. See `UNICODE_LICENSE.txt`.
