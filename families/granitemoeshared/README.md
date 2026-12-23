# GraniteMoeShared text continuation

This family builds a single-GPU TensorRT bundle for
[ibm-research/moe-7b-1b-active-shared-experts](https://huggingface.co/ibm-research/moe-7b-1b-active-shared-experts).
It implements the `text_continuation` Task. Each decoder layer combines the
router-selected experts with an always-active shared SwiGLU branch. KV caching
supports token-by-token decoding and chunked prefill.

The bundle supports one request at a time and a configurable context capacity up
to the checkpoint's configured limit. The builder validates the Hugging Face
safetensors layout and the Digits plus ByteLevel BPE tokenizer. The tokenizer
omits some embedding rows. The decoder preserves those generated token IDs in the
result and skips them when constructing the text, matching the reference decoder.

The checkpoint is stored in FP32. A build is BF16 by default (`--precision fp32` keeps the
FP32 network): the q, k, v and o projections, the packed routed-expert and shared-expert
projections and the tied output head run as BF16 GEMMs with FP32 accumulation and FP32
results, with the weights stored in BF16. The residual stream, the norms, RoPE, the router,
the attention scores and weighted sums, the KV cache and the expert mix stay FP32, so the
runtime and the cache layout are unchanged.

TensorRT 11.5, 4096-row cache, decode step under a CUDA graph at cache row 600, 128-row
prefill chunk, a request of a 512-token prompt and 128 decode steps (FP32 / BF16):

| GPU | Decode step | Prefill chunk | Request | Plan |
|---|---|---|---|---|
| B200 | 11.36 / 9.05 ms (1.26x) | 52.0 / 18.8 ms (2.77x) | 1663 / 1234 ms (1.35x) | 23.8 / 12.0 GiB |
| B300 | 10.99 / 8.85 ms (1.24x) | 50.4 / 18.5 ms (2.72x) | 1609 / 1207 ms (1.33x) | 23.8 / 12.0 GiB |

Teacher-forced on 48 held-out 256-token windows (12,288 tokens) against Transformers FP32,
the BF16 bundle has a mean KL of 0.0011, 97.3% top-1 agreement and a perplexity of 5.828
(Transformers FP32 5.818); no logit is non-finite.

## FP8 quantization

`quantization="fp8"` (BF16 builds; the default stays `none`) quantizes the original checkpoint
while the engine is built (`quantization.py`); FP8 weights are never stored. No FP8 or NVFP4
checkpoint of this model exists.

| Part | Precision |
|---|---|
| packed routed-expert gate/up and down projections of all layers | FP8 W8A8: one weight scale `amax / 448` per packed weight, static input scale |
| routed-expert down projection of layer 8 (input scale above 20 times the median of its kind) | BF16 |
| q, k, v and o projections, shared expert, router, embedding and tied head, norms, attention core | build precision |

The input scales in `fp8_activation_scales.json` are `max(abs(input)) / 448` (the ModelOpt
`FP8_DEFAULT_CFG` statistic) over 256 samples of Nemotron post-training conversations,
cnn_dailymail articles and WikiText-2 passages, at most 1024 tokens each; an expert projection sees only the
tokens routed to it (`calibrate_scales.py`, Transformers 5.2.0). The file also holds the scales
of the attention and shared-expert projections, and it is keyed by the config and the first
values of the final norm weight; other checkpoints raise. The attention and shared-expert
projections stay BF16: in FP8 they raise the KL below from 0.0055 to 0.0071 (shared expert) and
0.0083 (shared expert and q, k, v) with no measurable speed gain.

TensorRT 11.5, same setup as above (BF16 / FP8):

| GPU | Decode step | Prefill chunk | Request | Plan |
|---|---|---|---|---|
| B200 | 9.05 / 8.40 ms (1.08x) | 18.8 / 17.8 ms (1.05x) | 1234 / 1147 ms (1.08x) | 12.0 / 6.6 GiB |
| B300 | 8.85 / 8.15 ms (1.09x) | 18.5 / 17.3 ms (1.07x) | 1207 / 1113 ms (1.08x) | 12.0 / 6.6 GiB |

On the same 48 held-out windows, the FP8 bundle has a mean KL of 0.0055 to Transformers FP32,
96.0% top-1 agreement and a perplexity of 5.835 (BF16 bundle: 0.0011, 97.3%, 5.828); no logit is
non-finite.

NVFP4 (block 16, `add_dynamic_quantize`, input scale = FP8 input scale / 6) for the routed-expert
projections was measured on B200 and B300 and is not used: the decode step is 1.05x to 1.06x
faster than FP8 at 6.1 times the FP8 KL (0.034, top-1 92.0%, perplexity 5.947).

The validation manifests pin the checkpoint revision. Their test compares the
native CLI's greedy tokens and text of the FP32 and BF16 bundles with an offline FP32
Transformers reference.
See [UNICODE_LICENSE.txt](UNICODE_LICENSE.txt) for the tokenizer's Unicode data.

The tokenizer's category tables use [Unicode 16.0.0 UnicodeData.txt](https://www.unicode.org/Public/16.0.0/ucd/UnicodeData.txt).
Regenerate them with `python families/granitemoeshared/tools/generate_unicode_tables.py UnicodeData.txt families/granitemoeshared/runtime/unicode_tables.h`.
