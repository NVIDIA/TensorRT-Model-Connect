# MiniCPM-V 4.7 (`minicpmv4_7`)

`openbmb/MiniCPM-V-4.7-35B-A3B`: images and text to text. The bundle has a
vision engine and a single-token BF16 language decoder (Qwen3.5-MoE text: 40
layers, 30 Gated DeltaNet and 10 gated full-attention layers, 256 routed experts
with top-8 routing and a shared expert in every layer), built at builder
optimization level 1. Builds accept only `quantization=none`.

## Dense 1B checkpoint

The dense `openbmb/MiniCPM-V-4.7-1B` checkpoint is pinned in
`tests/manifests/minicpm-v-4.7-1b.json`. Its FP32 cases use a strict zero
logit-gap gate. Both cases passed the native CLI and official-reference E2E
on an H200 with TensorRT 11.4.0.106 before this upstream integration.
BF16 qualification and performance remain outstanding. The 35B BF16 thresholds
are unchanged.

## FP8 and NVFP4 quantization study (not shipped)

FP8 and NVFP4 builds of the decoder were built and measured against the BF16
default with TensorRT 11.5.0.63. Neither is shipped: both make requests slower.

| Build | Weights from | Routed experts (`gate_proj`, `up_proj`, `down_proj`) | Full-attention `q/k/v/o_proj` | Rest |
|---|---|---|---|---|
| FP8 | `openbmb/MiniCPM-V-4.7-35B-A3B-FP8` at `4b7b0537539b0ba6216bc4c4d0247d65956d40e2`, bytes reused as published | FP8 e4m3 weights, BF16 activations: Dequantize, Gather of the 8 selected experts, BF16 MatMul, per-output-channel scale applied in FP32 | FP8 weight times scale, stored as BF16 | BF16 |
| NVFP4 | self-quantized from the BF16 checkpoint (no NVFP4 checkpoint is published) | E2M1 weights with per-16 e4m3 block scales and a per-expert global scale `amax / (6 * 448)` (ModelOpt formula), BF16 activations, decoded in the graph | BF16 | BF16 |

The published FP8 checkpoint is compressed-tensors `float-quantized`
(`FP8_DYNAMIC`): per-channel weight scales and dynamic per-token activation
scales, so it has no static activation scale and the activations stay BF16. It
quantizes the routed experts and the full-attention projections; the Gated
DeltaNet projections, router, shared expert, embeddings, `lm_head` and vision
tower stay BF16.

Measurement: native CLI, six images (`tests/data/test_img.png` and five CORD
receipts), prompt "Describe this image in one sentence.", at most 48 new tokens,
builds measured in turn in one job per GPU (three rounds, median). Quality: the
FP32 Transformers model teacher-forced on each build's tokens (about 257 tokens),
share of tokens that are its top token, and the mean / largest logit gap to its
top logit.

| GPU | Build | Bundle GiB | Six requests ms (x BF16) | Decode ms per token (x BF16) | FP32 top token | Logit gap mean / max |
|---|---|---|---|---|---|---|
| B200 | BF16 (default) | 65.6 | 18185 | 7.17 | 98.8 % | 0.005 / 0.58 |
| B200 | FP8 | 35.7 (-46%) | 23327 (0.78x) | 9.07 (0.79x) | 98.8 % | 0.006 / 0.91 |
| B200 | NVFP4 | 22.5 (-66%) | 33700 (0.54x) | 12.99 (0.55x) | 96.1 % | 0.036 / 3.07 |
| B300 | BF16 (default) | 65.6 | 18084 | 7.13 | 98.8 % | 0.003 / 0.36 |
| B300 | FP8, decoder at level 3 | 35.7 | 25060 (0.72x) | 9.74 (0.73x) | 98.4 % (level 1) | 0.009 / 0.91 (level 1) |
| B300 | NVFP4 | 22.5 | 0.76x of FP8 (shared node) | | 97.3 % | 0.020 / 1.65 |

No build gave a non-finite logit. The B300 NVFP4 row comes from a busier node
(all builds 1.4x to 2.3x slower there); its ratio to FP8 is the median of the
three rounds (0.70x to 0.88x). On B200 the decoder at builder optimization level
3 made BF16 3% faster and FP8 2% faster (FP8 at level 3 is 0.78x of BF16 at level
3 and 0.81x of the level-1 default); on B300 FP8 at level 3 is 0.72x of the
default.

Why it is slower: each decode step picks 8 of 256 experts per layer with a
Gather. TensorRT does not accept a Gather on an FP8 or FP4 constant, so FP8
weights are dequantized before the Gather, and NVFP4 codes are gathered as 32-bit
words and decoded with integer arithmetic. One expert block (B200, four layers
in one engine) takes 53 us in BF16, 78 us in FP8 and 146 us in NVFP4.

| Format | Ship rule | Result |
|---|---|---|
| FP8 | >= 0.8x of the default speed on B200 and B300, small loss | 0.78x (B200) and 0.72x (B300); loss small. Not shipped. |
| NVFP4 | >= 0.8x of the FP8 speed, loss <= about 2x FP8 | 0.69x (B200) and 0.76x (B300) of FP8; mean logit gap 5.7x (B200) and 2.3x (B300) FP8. Not shipped. |
