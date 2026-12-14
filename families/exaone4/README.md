# EXAONE 4.0 32B

This family builds `LGAI-EXAONE/EXAONE-4.0-32B` revision
`a1d54d1c148c30881ed27e035b650da489b51b92` for native `ITextGeneration`.
The selected profile uses FP32, batch size one, tensor parallel size one,
a 128-position cache, and raw greedy generation. Published chat-formatted
strings can be passed as raw prompts.

The checkpoint uses per-head query/key RMS normalization, RoPE on sliding
attention layers, NoPE on global attention layers, and normalized attention
and feed-forward outputs before each residual addition. The family preserves
these operations and the checkpoint's Llama 3 frequency scaling. All GPU
math is expressed through TensorRT.

Embedding and output projections have separate engines. Each intervening
engine contains four consecutive decoder layers. This bounds host build
memory while preserving FP32 computation. The native runtime owns tokenization,
engine ordering, local/global cache masks, reset between requests, EOS, and
text decoding. The full FP32 checkpoint needs approximately 130 GB of GPU
weight storage, in addition to runtime workspace and cache allocations.

Bundle plans use checksummed, lossless Zstandard frames. The loader restores
the original TensorRT bytes with a bounded pipeline of one read and at most
two decompressions. It creates modules sequentially on the calling thread.
Compression reduces cold-start disk traffic without
changing precision or model math. Native builds require Zstandard development
headers and its shared library, in addition to ICU.

Install `requirements.txt` and `tests/requirements.txt`, build
`trtmc`, `trtmc_backend_trt`, `trtmc_model_exaone4`, `exaone4_e2e`,
`exaone4_tokenizer`, and `exaone4_plan_storage`, and set
`TRTMC_RUNTIME_ROOT` to the native build directory. Set
`TRTMC_EXAONE4_MODEL_DIR` to the pinned local checkpoint.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python3 -m tools.model_ci validate
PYTHONPATH=core/builder:apps/benchmark:. python3 -m pytest \
  families/exaone4/tests --e2e-model exaone4 -q
```

Run the full checkpoint case on the Internal premerge GPU lane or a local
GB300-class GPU with room for about 128 GB of FP32 weights and the runtime
buffers. The optional Community smoke GPU has 48 GB. The full checkpoint
case remains selected for Internal premerge at FP32.

The selected E2E checks two small engine groups against unmodified Transformers
5.3.0 at FP32 absolute and relative tolerance `5e-5`, including all cache values,
global NoPE, local RoPE, and sliding-window eviction. The real checkpoint must
match upstream greedy token IDs and text exactly for multilingual inputs and
repeated requests. Native tokenization includes Unicode, special, whitespace,
and empty inputs. Cache overflow must fail without affecting the next request.
