# EXAONE 4.0 32B

This family builds `LGAI-EXAONE/EXAONE-4.0-32B` revision
`a1d54d1c148c30881ed27e035b650da489b51b92` for native `ITextGeneration`.
The default build runs the projections, the embedding table, and the output
head as bf16 GEMMs with fp32 accumulation; RMS norms, rotary embedding,
attention, the residual stream, the KV cache, and every engine input and
output stay FP32. `--precision fp32` builds the previous all-FP32 profile.
Both use batch size one, tensor parallel size one, a 128-position cache, and
raw greedy generation. Published chat-formatted
strings can be passed as raw prompts.

The checkpoint uses per-head query/key RMS normalization, RoPE on sliding
attention layers, NoPE on global attention layers, and normalized attention
and feed-forward outputs before each residual addition. The family preserves
these operations and the checkpoint's Llama 3 frequency scaling. All GPU
math is expressed through TensorRT.

Embedding and output projections have separate engines. Each intervening
engine contains four consecutive decoder layers. This bounds host build
memory. The native runtime owns tokenization, engine ordering, local/global
cache masks, reset between requests, EOS, and text decoding. The bf16 build
needs about 60 GiB of GPU weight storage (the FP32 build about 130 GB), in
addition to runtime workspace and cache allocations.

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

Run the full checkpoint cases on the Internal premerge GPU lane or a local
GB300-class GPU with room for about 128 GB of FP32 weights and the runtime
buffers. The optional Community smoke GPU has 48 GB. The FP32 case, the
bf16 case (`exaone4-32b-bf16.json`), and the MXFP8 case
(`exaone4-32b-mxfp8.json`) are selected for Internal premerge.

The selected E2E checks two small engine groups against unmodified Transformers
5.3.0 at FP32 absolute and relative tolerance `5e-5`, including all cache values,
global NoPE, local RoPE, and sliding-window eviction. The real checkpoint must
match upstream greedy token IDs and text exactly for multilingual inputs and
repeated requests at FP32. The bf16 and MXFP8 cases may take another token
where the FP32 model has a near tie, so each native token is scored under the
FP32 Transformers model instead: the first token must be the FP32 greedy
token, and every token must be within the log-probability gaps of
`tests/thresholds/<case>.json` of the FP32 best token (bf16: 1.0 per token and
0.25 on average; measured at most 0.11 and 0.014). Native
tokenization includes Unicode, special, whitespace, and empty inputs. Cache
overflow must fail without affecting the next request.

## Precision

TensorRT 11.5.0.63, native runtime, one request at a time; a step is one
token through all engines (prompt = 16 steps for a 16-token prompt, decode =
mean of the next 64 steps). Quality is teacher-forced on 8 held-out texts
(English, Korean, French, code, math, chat; 728 positions) against FP32
Transformers 5.3.0, whose perplexity on them is 4.894:

| GPU | Build | Decode step | Prompt (16 steps) | KL mean | Top-1 | Perplexity |
|---|---|---|---|---|---|---|
| B200 | FP32 | 46.7 ms | 737 ms | | | |
| B200 | bf16 | 37.4 ms (1.25x) | 639 ms (1.15x) | 0.00105 | 98.4% | 4.892 |
| B300 | FP32 | 57.3 ms | 963 ms | | | |
| B300 | bf16 | 47.3 ms (1.21x) | 789 ms (1.22x) | 0.00115 | 98.2% | 4.885 |

The bundle shrinks from 55 to 47 GB on disk (zstd) and the bf16 plans hold
59.6 GiB of weights. Each step copies the FP32 KV cache of every block
between host and GPU, so the native step is much longer than the GPU time of
the bf16 engines (15.0 ms on B200, 13.2 ms on B300 with the caches kept on
the GPU). bf16 is the checkpoint dtype, so the bf16 weights are exact; no
non-finite value was seen. fp16 is not offered: the residual stream is not
normalized before the projections.

## Quantization

`--quantization mxfp8` (with the default bf16 precision) runs the query, key,
value, output, gate, up, and down projections of every decoder layer as
MXFP8 GEMMs: FP8 E4M3 values with one power-of-two (E8M0) scale per 32
inputs. The build computes the weight values and scales from the BF16
checkpoint; TensorRT quantizes each token's activations at run time. No
scale file or calibration data is used. The embedding table and the output
head stay bf16. The build accepts only the BF16 checkpoint; a checkpoint with
a `quantization_config` is refused.

TensorRT 11.5.0.63, measured as in the precision section (engine step = GPU
time of one step with the caches kept on the GPU):

| GPU | Build | Plans | Engine step | Native decode step | KL mean | Top-1 | Perplexity |
|---|---|---|---|---|---|---|---|
| B200 | bf16 | 59.6 GiB | 15.0 ms | 37.4 ms | 0.00105 | 98.4% | 4.892 |
| B200 | MXFP8 | 31.7 GiB | 12.6 ms (1.19x) | 37.6 ms (0.99x) | 0.0066 | 97.3% | 4.939 |
| B300 | bf16 | 59.6 GiB | 13.2 ms | 47.3 ms | 0.00115 | 98.2% | 4.885 |
| B300 | MXFP8 | 31.7 GiB | 12.1 ms (1.09x) | 49.1 ms (0.96x) | 0.0066 | 97.3% | 4.939 |

MXFP8 halves the GPU memory of the weights; the native step barely changes
because the runtime copies the KV cache through host memory. The MXFP8 E2E
case uses the bf16 scoring rule with a largest gap of 1.5 and a mean of 0.3
(measured at most 0.49 and a mean of 0.10 on B200 and B300); builds whose
MXFP8 weights are quantized from 0.1x or 0.3x the checkpoint weights fail it.

Not offered: FP8 weight-only (per-channel E4M3 weights, bf16 activations) gave
47.5 GiB of plans and a 1.35x slower engine step than bf16 on B200 (KL
0.0038). NVFP4 needs a calibrated activation scale per projection in
TensorRT 11.5; with calibrated scales and the MLP in NVFP4 the KL was 0.055
(8.4x MXFP8) at a 1.36x faster engine step than MXFP8.
