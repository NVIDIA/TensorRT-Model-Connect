# Granite SWA MoE token features

This family builds `ibm-granite/granite-swash-3b-a600m` at revision
`568a94fcfeff42a8cab9ee2ffea89fde12071282` for `text_to_token_features`,
bf16 (the default) or FP32, one sequence, and one GPU. It implements all 28 causal transformer
blocks, grouped-query attention, learned attention sinks, the checkpoint's
full/sliding attention pattern, rotary positions, residual and embedding
scales, top-four routing over 48 SwiGLU experts, the shared SwiGLU MLP,
and final RMS normalization. It returns 1280-dimensional token rows.

Inputs are exact token IDs and contiguous positions beginning at zero.
Every supplied token is valid, including the pad token ID. The default
profile covers 1 through 192 tokens; local attention uses a 128-token window.
Generation, KV reuse, tokenizer input, tensor parallelism, and FP16 are
outside this feature Task slice.

The direct test compares native output with the independent Transformers
5.16.1 FP32 `GraniteMoeSWAModel` at `atol=0.001`, `rtol=0.0001` across
lengths 1, 5, 128, 129, and 192, then repeats a short request on the same
bundle. It also checks invalid native token and position inputs. The bf16
and FP8 manifests run the same requests and a 111-token English paragraph; they
bound
the cosine of every feature row and, on the paragraph, the mean KL divergence
and top-1 agreement of the next-token distributions of the tied output head
against the FP32 backbone.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/granitemoe_swa/tests --e2e-model granitemoe_swa -q
```

Set `TRTMC_GRANITEMOE_SWA_MODEL_DIR` to the pinned checkpoint directory,
`TRTMC_BINARY` to `trtmc`, and `TRTMC_RUNTIME_ROOT` to the native build directory.

## Precision

The checkpoint is stored in bf16, and bf16 is the default. The bf16 engine keeps
the residual stream, the RMS-norm statistics, the rotary products, the attention
scores, Softmax and sink terms, the router (on the FP32 norm output), the expert
mix and the output in FP32; the projections, the expert and shared MLP products,
the embedding table and the attention products run in bf16.

TensorRT 11.5, default 192-token profile, GPU time of one request, bf16 against
FP32 (all 48 experts run on every token, as in the FP32 graph):

| GPU | 32 tokens | 192 tokens | Plan |
|---|---|---|---|
| B200 | 3.90 / 8.88 ms (2.3x) | 9.52 / 34.75 ms (3.7x) | 5.6 / 11.3 GiB |
| B300 | 3.69 / 8.54 ms (2.3x) | 9.09 / 33.53 ms (3.7x) | 5.6 / 11.3 GiB |

On 64 held-out windows of at most 192 tokens (40 from the WikiText-2 test split,
24 cnn_dailymail test articles; 12,129 predicted tokens), the tied output head
applied to the bf16 features has a mean KL divergence of 1.3e-3 against the FP32
Transformers model, 98.4% top-1 agreement and perplexity 18.28 to 18.29 (FP32
18.28); the lowest feature-row cosine is 0.93 and no value is non-finite.

## FP8 quantization

`quantization="fp8"` (bf16 builds; the default stays `none`) quantizes the original
checkpoint while the engine is built (`quantization.py`); FP8 weights are never
stored. No FP8 or NVFP4 checkpoint of this model exists.

| Part | Precision |
|---|---|
| packed expert gate, up and down weights of all 28 layers (87% of the weights) | FP8 W8A8: one weight scale `amax / 448` for the gate, up or down weights of all experts of a layer, static input scale |
| q, k, v and o projections, shared MLP, router, embedding, norms, rotary products, expert mix, attention core | build precision |

The input scales in `fp8_activation_scales.json` are `max(abs(input)) / 448` (the
ModelOpt `FP8_DEFAULT_CFG` statistic) over 192 Nemotron post-training conversations,
128 cnn_dailymail training articles and 64 WikiText-2 training windows, at most 1024
tokens each; the expert down input is taken over the tokens routed to each expert
(`calibrate_scales.py`, Transformers 5.16.1). No scale is above 20 times the median
of its kind. The file is keyed by the config and the first values of the final norm
weight; other checkpoints raise. The attention projections and the shared MLP stay
bf16: in FP8 they raise the KL below from 0.0061 to 0.0141 (top-1 93.8%) and are
not faster (192-token request 8.44 against 8.26 ms on B200).

TensorRT 11.5, GPU time of one request, bf16 against FP8; the plan has 56 FP8 GEMM
layers (gate and up share one):

| GPU | 32 tokens | 192 tokens | 2048 tokens (2048-token profile) | Plan |
|---|---|---|---|---|
| B200 | 3.90 / 3.47 ms (1.12x) | 9.52 / 8.23 ms (1.16x) | 88.8 / 81.4 ms (1.09x) | 5.6 / 3.2 GiB |
| B300 | 3.69 / 3.35 ms (1.10x) | 9.09 / 8.28 ms (1.10x) | 85.8 / 78.2 ms (1.10x) | 5.6 / 3.2 GiB |

On the 64 held-out windows above, the FP8 features give a mean KL divergence of
0.0061 to 0.0063 against the FP32 Transformers model, 96.0 to 96.1% top-1 agreement
and perplexity 18.31 to 18.32 (bf16 18.28 to 18.29); the lowest feature-row cosine
is 0.74 and no value is non-finite. The FP8 E2E case fails with the input scales
scaled by 0.1 or 0.3.
