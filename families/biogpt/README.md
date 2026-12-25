# BioGPT

This family builds `microsoft/biogpt` revision
`eb0d815e95434dc9e3b78f464e52b899bee7d923` for native `ITextGeneration`.
The selected profile uses fp16 (see Precision), batch size one, tensor
parallel size one, a 256-position default cache, and raw greedy generation.
This leaves room for an input prompt with the public request default of 128
new tokens.
Prompts are limited to 64 KiB of UTF-8 input before Moses and BPE processing.
The tokenized prompt and requested generation must also fit the bundle cache.
A non-blocking CUDA stream orders decoder work, token uploads, and logit
downloads. Each Task reuses pinned staging after the stream confirms completion.

The decoder preserves scaled token embeddings, learned positions with the
published two-position offset, pre-normalized attention and feed-forward
branches, ERF GELU, final normalization, and the tied output projection.
Upstream BioGPT uses LayerNorm's default epsilon `1e-5` even though its
published configuration contains `layer_norm_eps=1e-12`; this family follows
the reference implementation. All GPU math runs through TensorRT.

The native tokenizer implements the checkpoint's English Moses preprocessing,
Unicode word BPE, special tokens, and Moses detokenization. The builder stores
the upstream Sacremoses character tables, expressions, and abbreviation lists
as bundle data. The runtime requires ICU and has no Python dependency.

Install the family `requirements.txt`, `tests/requirements.txt`, and the ICU
development package with the `uc` and `i18n` components (`libicu-dev` on
Ubuntu). Configure the native build with `TRTMC_BUILD_TESTS=ON` and use the
pinned checkpoint from the local Hub cache or set `TRTMC_BIOGPT_MODEL_DIR` to
its directory.

```bash
cmake --build build --target trtmc trtmc_backend_trt trtmc_model_biogpt biogpt_e2e biogpt_tokenizer
export TRTMC_NATIVE_BUILD_DIR="$PWD/build"
export TRTMC_RUNTIME_ROOT="$TRTMC_NATIVE_BUILD_DIR"
export TRTMC_BINARY="$TRTMC_RUNTIME_ROOT/trtmc"
PYTHONPATH=core/builder:apps/benchmark:. python3 -m tools.model_ci validate
PYTHONPATH=core/builder:apps/benchmark:. python3 -m pytest \
  families/biogpt/tests --e2e-model biogpt -q
```

The selected test compares all logits and cache tensors with unmodified
Transformers 5.3.0 at FP32 absolute and relative tolerance `5e-5`. The FP32
case requires exact token IDs and decoded text for the real checkpoint,
including repeated requests and recovery after cache overflow. The fp16 case
requires every generated token to be at most 1.0 logit below the FP32 model's
top logit for the same prefix, at least half of the generated tokens to equal
the FP32 greedy tokens, and a teacher-forced KL of the engine against the FP32
model of at most 0.001.
Focused native tokenizer cases cover biomedical punctuation, abbreviations,
numbers, Unicode, contractions, special tokens, and empty inputs.

## Precision

The default build is fp16 (`--precision fp16`); `bf16` and `fp32` are also
accepted. In fp16 the projections, GELU and the output projection run in fp16.
The embeddings are added, and the residual stream, the layer norms, the
attention scores and softmax, the KV cache and the logits stay float32, so the
runtime is the same for every precision.

TensorRT 11.5, one decode step at 128 cached rows (256-row cache):

| Build | B200 | B300 | Plan |
|---|---|---|---|
| fp32 | 1.177 ms | 1.119 ms | 1,324 MiB |
| fp16 | 0.961 ms (1.22x) | 0.906 ms (1.24x) | 663-666 MiB |
| bf16 | 0.998 ms | 1.009 ms | 663-666 MiB |

Against the FP32 Transformers model on 4,096 next-token positions of WikiText-2
test text, fp16 has KL 1.3e-5 (B300) / 1.4e-5 (B200), top-1 agreement 99.6%
and perplexity 86.897 / 86.885 against 86.912, and the greedy continuations
of 8 biomedical prompts (32 tokens) are identical; no output is non-finite.
bf16 is less exact (KL 2.9e-4 / 3.0e-4, top-1 98.2%, 5 of 8 continuations
identical). The step is short and
dominated by kernel launches, so halving the weight bytes gives 1.22-1.24x.
