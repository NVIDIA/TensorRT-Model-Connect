# Qwen4-MoE

Self-contained TensorRT-Model-Connect family for `Qwen4MoeForConditionalGeneration`
(`model_type: "qwen4_moe"`), targeting checkpoints such as
[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).

## Supported tasks and precision

- Tasks: `images_text_to_text` (default), `video_text_to_text`, `text_continuation`
- Precision: `bf16` (native checkpoint precision with explicit FP32 accumulations
  for RMSNorm, LayerNorm, softmax, attention scoring, RoPE, Gated DeltaNet
  recurrent state, MoE router selection, PLE dilated convolution, and output logits)
- Parallelism: single GPU (`tensor_parallel_size=1`, `context_parallel_size=1`,
  `max_batch_size=1`)
- Visual profile and scratch space: visual token budget matches `max_input_length`
  (`min(4096, max_sequence_length - 1)`); the 38.15 GiB host PLE lexical table is
  extracted into an owner-only directory under the system temporary directory
  (overrideable with `TMPDIR`) and removed on teardown.

## Architecture

- Vision encoder (`visual.plan`): 27-block ViT with 3D Conv patch embedding,
  bilinearly interpolated learned positional embeddings, 2D axial RoPE, and a
  PatchMerger projecting merged visual tokens into the language model width.
- Language decoder: 4-stream hyper-connection residual backbone combining
  Gated DeltaNet (`linear_attention`) layers, Qwen Sparse Attention (`full_attention`
  / `indexed_attention`) layers with compressed block indexers and interleaved
  M-RoPE, a Per-Layer Embedding (PLE) lexical n-gram lookup stage (`ngram_bf16.bin`
  streamed from host storage), and sparse top-k Mixture-of-Experts with the routed
  experts resident on the GPU (see Routed experts below).
- Native C++ runtime: segment-based anti-injection Qwen4 chat encoder and BPE
  tokenizer, Qwen2VL/Qwen3VL bicubic image/video preprocessing, M-RoPE position
  indexing, and seeded SplitMix64 sampling through the public C/C++ Task SDK.

## Routed experts

The bundle stores the BF16 `gate_up_proj` and `down_proj` stacks of each layer
once (`experts.<layer>.bin`, 1.5 GiB per layer for Qwen4-35B-A3B). The runtime
uploads them to the GPU when it loads the bundle and binds them as inputs of two
engines shared by all layers, which also apply the routing weights, the shared
expert and the stream injection:

| Engine | Rows | Layout |
|---|---|---|
| `moe.decode.plan` | 1 | Gathers the 8 selected experts' matrices, then GEMMs |
| `moe.prefill.plan` | 2 to the prompt chunk | Runs all experts on all rows as one batched GEMM per projection (reads each expert once), then takes each row's 8 outputs |

Both keep the FP32 expert GEMMs and the BF16 rounding points of the previous
per-expert engine. Sparse full-attention layers run attention in 16-row
sub-chunks and the experts once per prompt chunk. The expert stacks take 60 GiB
of GPU memory (peak 79.7 GB during the requests below), so one 180 GB B200 or
288 GB B300 holds the whole model; loading a bundle takes about twice as long as
before (70 s on B200, 100 s on B300) because the stacks are uploaded at load.

Same setup as the study below (TensorRT 11.5.0.63, sequence capacity 4096,
greedy, five requests, 64 new tokens, `trtmc_benchmark_worker`). Before: the
per-expert `expert.plan` with weights copied per call; after: resident experts.

| GPU | Decode ms per token (wall), before / after | Decode ms per token (engine GPU time) | First token, image | First token, text | 64-token text request |
|---|---|---|---|---|---|
| B200 | 462 / 43 (10.7x) | 15.2 / 12.6 | 25.8 / 0.95 s (27x) | 4.39 / 0.19 s (23x) | 33.4 / 2.9 s (11.5x) |
| B300 | 648 / 55 (11.8x) | 20.6 / 12.8 | 36.3 / 1.0 s (36x) | 6.26 / 0.21 s (30x) | 47.0 / 3.7 s (12.7x) |

Teacher-forced against the BF16 Transformers 5.26.0 model (same method as the
study's Quality table), the greedy tokens are the model's top token 93.1 %
(B200) and 93.9 % (B300) of the time, mean logit gap 0.022 and 0.026, no
non-finite logit (before: 91.4 %, 0.040). Both short answers are unchanged;
the longer answers leave the previous build's tokens at near-ties (logit gap
at most 1.4), as the previous build itself does between B200 and B300.

Decode is still host bound (43 to 55 ms wall against 13 ms of engine time): the
attention caches and Gated DeltaNet states of every layer still pass through
host memory on each call.

## FP8 and NVFP4 quantization study

This family builds only `--quantization none`. FP8 for this model is the
separate [`qwen4_moe_fp8`](../qwen4_moe_fp8/README.md) family, which builds the
published `Qwen/Qwen4-35B-A3B-FP8` checkpoint. An NVFP4 build of the published
`nvidia/Qwen4-35B-A3B-NVFP4` checkpoint was measured on top of that family and
is not shipped. Numbers below: TensorRT 11.5.0.63, one GPU, sequence capacity
4096, greedy decoding, `enable_thinking` false, five requests (two image
prompts on `tests/data/test_img.jpeg`, three text prompts), 64 new tokens,
in-process timing with `trtmc_benchmark_worker`, median of three runs.

### Speed

| GPU | Build | Bundle GiB | Decode ms per token (wall) | Decode ms per token (engine GPU time) | First token, image / text |
|---|---|---|---|---|---|
| B200 | BF16 (`qwen4_moe`, default) | 107.5 | 462 | 15.2 | 25.8 s / 4.39 s |
| B200 | FP8 (`qwen4_moe_fp8`) | 57.1 | 17.3 (26.7x) | 15.5 | 4.59 s / 0.57 s |
| B200 | NVFP4 (study) | 44.0 | 28.0 (0.62x of FP8) | 26.1 | 7.46 s / 0.90 s |
| B300 | BF16 (`qwen4_moe`, default) | 107.5 | 648 | 20.6 | 36.3 s / 6.26 s |
| B300 | FP8 (`qwen4_moe_fp8`) | 57.1 | 16.7 (38.8x) | 15.3 | 4.81 s / 0.58 s |
| B300 | NVFP4 (study) | 44.0 | 27.7 (0.60x of FP8) | 25.2 | 7.24 s / 0.87 s |

- B300 FP8: decode from a text-only run; the image first-token times come from a
  second run with all five requests on a busier shared node (decode 18.7 ms per
  token there, so NVFP4 is 0.60x to 0.68x of FP8 on B300).
- The BF16 rows were measured before the routed experts were made resident
  on the GPU (see [Routed experts](#routed-experts)): each selected expert's
  weights were then copied from the bundle for every call, so the wall time
  per token was 30x the engine GPU time.
- The FP8 family keeps all experts in the engine as packed constants and
  gathers the selected ones per token, so it was 27x to 39x faster than the
  default build at the time. Its decode wall time is close to its engine time,
  so it is still 2.5x (B200) to 3.3x (B300) faster than the default build with
  resident BF16 experts.

### NVFP4 recipe (study code, not committed)

| Part | Recipe |
|---|---|
| Routed experts | Published E2M1 codes (`weight`, uint8) and E4M3 block scales per 16 columns (`weight_scale`) as int32 word constants, per-expert FP32 global scale (`weight_scale_2`); Gather of the 8 selected experts, integer nibble unpack, E2M1 and E4M3 lookup decode, BF16 activations (W4A16) |
| PLE n-gram table | Published FP8 with one FP32 scale (same reader as the FP8 family) |
| Rest | BF16, equal to the BF16 parts of the FP8 checkpoint |

There is no FP4 GEMM: TensorRT refuses a Gather on an FP4 (or FP8) constant,
so the codes stay packed in int32 words and are decoded after the Gather, the
same way the FP8 family decodes its E4M3 bytes. One MoE layer probe (four
layers in one engine, per layer):

| GPU | Rows | FP8 family path | NVFP4 path | BF16 experts resident in the engine |
|---|---|---|---|---|
| B200 | 1 | 193 us | 223 us (0.87x) | 44 us |
| B200 | 32 | 5364 us | 6970 us (0.77x) | 2058 us |
| B300 | 1 | 187 us | 219 us (0.85x) | 43 us |
| B300 | 32 | 5212 us | 6778 us (0.77x) | 2002 us |

### Quality

The BF16 Transformers 5.26.0 model was teacher-forced on each B200 build's
greedy tokens (173 or 174 tokens over the five requests): share of tokens that
are its top token, and gap between its top logit and the logit of the engine
token.

| Build (B200) | Top token share | Logit gap mean / max | Non-finite logits |
|---|---|---|---|
| BF16 (`qwen4_moe`, default) | 91.4 % | 0.040 / 1.38 | none |
| FP8 (`qwen4_moe_fp8`) | 97.7 % | 0.014 / 1.38 | none |
| NVFP4 (study) | 94.2 % | 0.113 / 5.88 (7.8x FP8) | none |

All builds on both GPUs answer the test prompts correctly (white car, the
first five primes). NVFP4 is the only build that changes a first token on the
image prompts (`" White"` instead of `" white"`).

### Decision

| Format | Ship rule | Result |
|---|---|---|
| FP8 | >= 0.8x of the default speed on B200 and B300, small loss, no NaN | Shipped as `qwen4_moe_fp8`; 26.7x (B200) and 38.8x (B300) of the default decode speed before the routed experts were resident, 2.5x and 3.3x after |
| NVFP4 | >= 0.8x of the FP8 speed, loss <= about 2x FP8 | 0.62x (B200) and 0.60x to 0.68x (B300) of FP8 decode speed; mean logit gap 7.8x the FP8 gap (B200). Not shipped. |

NVFP4 makes the bundle 23% smaller than FP8, but the decode of 4-bit codes
after the Gather costs more than the smaller weights save. Measure it again
when TensorRT can gather FP4 constants directly or a fused MoE kernel is used.

See [NOTICE](NOTICE) and the repository root `ASSET_LICENSES.md` for checkpoint
and test-asset license terms.
