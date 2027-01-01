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
The build accepts only `precision=fp16`; `quantization=fp8` runs the decoder
projections as FP8 GEMMs (next section).

## FP8 quantization

`quantization=fp8` quantizes the checkpoint's FP16 weights while the bundle is
built; no quantized weights or scales are stored or downloaded, and no
calibration step is needed. The default stays `quantization=none`.

- Quantized: q, k, v, o, gate, up and down projections of all 40 layers (W8A8,
  FP8 e4m3). Each weight has one per-tensor scale `max(abs(weight)) / 448`.
- Activation scales are computed by the engine for every call: each projection
  input is divided by `max(abs(input)) / 448` over the current rows, rounded to
  FP8, and the FP32 GEMM output is multiplied back. q, k, v, gate and up share
  one quantized input.
- Not quantized: the embedding and the tied output projection, LayerNorm,
  rotary encoding, attention, the KV cache (FP16) and the logits.

Each projection runs as one FP8 x FP8 GEMM whose epilogue applies the input
scale (7 per layer and profile). Measured with TensorRT 11.5.0.63 against the default FP16 build, both
with `max_sequence_length=2048`; decode is one token with a CUDA graph at cache
row 512 or 1,536, prefill one 256-token chunk, engine time only:

| GPU | Build | Plan | Decode @512 | Decode @1536 | Prefill 256 |
|---|---|---|---|---|---|
| B200 | FP16 (default) | 65.2 GiB | 15.90 ms | 19.71 ms | 28.88 ms |
| B200 | FP8 | 34.6 GiB | 9.48 ms (1.68x) | 13.16 ms (1.50x) | 20.08 ms (1.44x) |
| B300 | FP16 (default) | 69.1 GiB | 13.99 ms | 20.62 ms | 22.49 ms |
| B300 | FP8 | 38.5 GiB | 10.21 ms (1.37x) | 16.63 ms (1.24x) | 21.53 ms (1.04x) |

Quality, teacher-forced on 16 WikiText-2 test windows (256-token prompt, 256
scored tokens each, 4,096 tokens) against the FP32 Transformers model:

| Build | KL mean | KL p99 | Top-1 agreement | Perplexity (FP32: 6.627) | Non-finite |
|---|---|---|---|---|---|
| FP16 (default), B200 | 0.00016 | 0.0014 | 99.3% | 6.627 | 0 |
| FP8, B200 | 0.0043 | 0.037 | 97.1% | 6.650 | 0 |
| FP8, B300 | 0.0042 | 0.040 | 97.2% | 6.644 | 0 |

A Quantize whose scale is computed in the network is not lowered to an FP8 GEMM
by TensorRT 11.5 (it runs FP16 GEMMs on FP8-rounded inputs, 0.74x of the FP16
build on B300), which is why the input is divided by its scale before a
Quantize with scale 1.

NVFP4 was measured and is not offered. Gate and up in NVFP4 (block 16) with FP8
elsewhere decode in 13.69 ms (B200) and 13.72 ms (B300) at row 512, 0.69x and
0.74x of FP8, with KL 0.024 and 0.023 (5.6x the FP8 KL). The whole MLP in NVFP4
decodes in 12.15 ms on B300 (0.84x of FP8) with KL 0.035 (8.2x).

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

The FP8 case (`c4ai-command-r-v01-fp8`) builds with `quantization=fp8`. Each
native token must be within 4 logits of the Transformers FP16 top logit, and the
engine, teacher-forced along a 96-token Transformers greedy continuation, must
keep the mean KL to Transformers FP16 at or below 0.03
(`tests/thresholds/c4ai-command-r-v01-fp8.json`; measured 0.011 on B200 and
B300).

The focused tests check configuration and weight mapping, compare a tiny random
Cohere decoder's TensorRT prefill and decode logits with Transformers (and the
FP8 engine with Transformers running the same FP8 rounding), and compare the
native tokenizer with `tokenizers` on the pinned `tokenizer.json`.

## Limits

- One GPU with about 90 GB of free memory for the 2,048-token profile (about
  50 GB with `quantization=fp8`).
- No tensor parallelism, batching, NVFP4 or INT quantization, or context beyond
  `max_position_embeddings`; `rope_scaling` and `use_qk_norm` checkpoints are
  rejected.
- The `tool_use` and `rag` chat templates are not applied by the runtime.
