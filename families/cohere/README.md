# Cohere

The `cohere` family runs the dense `CohereForCausalLM` decoder through the
`text_continuation` Task. The initial checkpoint is
[CohereLabs/c4ai-command-r-v01](https://huggingface.co/CohereLabs/c4ai-command-r-v01)
(Command R, 35B parameters) at revision `760ddb6c203d87ebdbe3c9785b49570e1bf95585`.

## Checkpoint access

The checkpoint is gated and licensed under CC-BY-NC-4.0. Accept the license on
the model page, then make a Hugging Face read token available (for example in
`~/.cache/huggingface/token` or `HF_TOKEN`) and stage the pinned revision:

```bash
hf download CohereLabs/c4ai-command-r-v01 \
  --revision 760ddb6c203d87ebdbe3c9785b49570e1bf95585
```

The FP16 safetensors take 70 GB. Building also holds the weights in host memory
and writes a bundle of about the same size.

## Topology and precision

Each layer applies one bias-free LayerNorm and adds attention and the SwiGLU MLP
to the residual in parallel. Rotary encoding rotates adjacent (interleaved)
feature pairs, the output projection reuses the input embedding, and logits are
multiplied by `logit_scale`.

The bundle embeds the checkpoint's FP16 weights and runs the projections as FP16
GEMMs. LayerNorm statistics, rotary arithmetic, attention scores and
probabilities, the residual stream, and logits are FP32. The KV cache is FP16.
The build accepts only `precision=fp16`.

## Runtime contract

One engine holds a 256-token chunked-prefill profile and a single-token decode
profile that share weights and a fixed-capacity KV cache on one GPU, with one
sequence per request. `max_sequence_length` sets the cache capacity for the
prompt plus the generated tokens. It defaults to the checkpoint's
`max_position_embeddings` (8,192) and the manifest uses 2,048.

A text prefix is NFC-normalized and tokenized natively with `<BOS_TOKEN>`
prepended, as the checkpoint's tokenizer template does. A token-ID prefix is
used as given. For conversation, format the prefix with the checkpoint's chat
template before calling the Task; generation stops at `<|END_OF_TURN_TOKEN|>`.
The Task supports greedy decoding and top-k, top-p and min-p sampling.

## Validation

The pinned E2E cases compare greedy token IDs and decoded text with the FP16
Transformers model on identical inputs. Run them with the Cohere runtime plugin
built and the pinned checkpoint in the local Hugging Face cache.
`TRTMC_BINARY` names the `trtmc` executable, and `TRTMC_RUNTIME_ROOT` contains
`libtrtmc_backend_trt.so` and `libtrtmc_model_cohere.so`:

```bash
export TRTMC_BINARY="$PWD/build/trtmc"
export TRTMC_RUNTIME_ROOT="$PWD/build"
pytest families/cohere/tests/test_e2e.py --e2e-model cohere
```

The focused tests check configuration and weight mapping, compare a tiny random
Cohere decoder's TensorRT prefill and decode logits with Transformers, and
compare the native tokenizer with `tokenizers` on the pinned `tokenizer.json`.

## Limits

- One GPU with about 90 GB of free memory for the 2,048-token profile.
- No tensor parallelism, batching, quantization, or context beyond
  `max_position_embeddings`; `rope_scaling` and `use_qk_norm` checkpoints are
  rejected.
- The `tool_use` and `rag` chat templates are not applied by the runtime.
