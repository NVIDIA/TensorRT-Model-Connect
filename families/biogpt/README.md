# BioGPT

This family builds `microsoft/biogpt` revision
`eb0d815e95434dc9e3b78f464e52b899bee7d923` for the public `text_continuation` v1.0 Task.
The selected profile uses FP32, batch size one, tensor parallel size one,
a 256-position default cache, and raw greedy generation. This leaves room
for an input prompt with the original direct C++ interface’s 128-token request
default. With the new C11 and C++17 Task and `trtmc run`, the default is 16;
an explicit nonpositive signed 32-bit budget also selects 16. Pass 128 to
request the direct interface’s default through the SDK. The SDK accepts UTF-8
text or already-tokenized IDs, returns generated IDs and decoded text, and
starts an empty ID sequence at the checkpoint BOS. Empty UTF-8 text still
uses the checkpoint tokenizer. Explicit `text_generation`
builds and existing legacy bundles retain the original interface.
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
Transformers 5.3.0 at FP32 absolute and relative tolerance `5e-5`. It requires
exact token IDs and decoded text for the real checkpoint, including repeated
requests and recovery after cache overflow. Focused native tokenizer cases
cover biomedical punctuation, abbreviations, numbers, Unicode, contractions,
special tokens, and empty inputs.
