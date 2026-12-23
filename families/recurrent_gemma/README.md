# RecurrentGemma

This family implements the `text_continuation` task for
[google/recurrentgemma-2b-it](https://huggingface.co/google/recurrentgemma-2b-it), a Griffin
model with two recurrent (RG-LRU) blocks for each local-attention block. It builds a BF16
batch-one step engine with fixed per-layer convolution, recurrent and KV state.

## Quantization

`quantization="fp8"` (BF16 precision, the default stays `none`) quantizes the original BF16
checkpoint while the engine is built (`quantization.py`); FP8 weights are never stored. No FP8
or NVFP4 checkpoint of this model is published. The recipe follows the hybrid-model guideline
of ModelOpt (static per-tensor scales, max calibration):

| Part | Precision |
|---|---|
| gate, up and down projections of the 26 layers | FP8 W8A8: weight scale `amax / 448`, static input scale |
| `linear_x`, `linear_y` and `linear_out` of the 18 recurrent blocks | FP8 W8A8 |
| q, k, v and output projections of the 8 attention blocks | FP8 W8A8 |
| biases | BF16, added in FP32 as in the BF16 engine |
| RG-LRU gates, convolution, recurrent state, embedding (also the tied head), norms | BF16 (FP32 state) |

The input scales in `fp8_activation_scales.json` come from ModelOpt `FP8_DEFAULT_CFG` over
192 samples of the Nemotron post-training set v1 (code, math and STEM, rendered with the chat
template, at most 1024 tokens each, `calibrate_scales.py`, Transformers 5.2.0). No scale is
above 20 times the median of its kind, so every listed projection is FP8. The file is keyed by
the decoder config and the first values of the final norm weight; other checkpoints raise.

TensorRT 11.5, 2048-token state, a 491-token prompt and 128 generated tokens through
`trtmc run` (median of 8 runs: 2 builds x 4 runs; the step engine reads the prompt one token at
a time, so the prompt gains like decode). The request time is the prompt time plus 128 decode
steps:

| GPU | Decode BF16 / FP8 | Prompt (491 tokens) | Request | Bundle |
|---|---|---|---|---|
| B200 | 374 / 412 tokens/s (1.10x) | 1084 / 970 ms | 1426 / 1281 ms (1.11x) | 5.42 / 3.43 GB |
| B300 | 337 / 375 tokens/s (1.11x) | 1076 / 936 ms | 1456 / 1278 ms (1.14x) | 5.42 / 3.43 GB |

The B300 plan has 112 FP8 GEMM kernels for the 164 FP8 projections (projections that share an
input run as one GEMM).

Against Transformers 5.2.0 in BF16 on 32 WikiText-2 test articles (6144 teacher-forced tokens
after a 64-token prompt), the FP8 engine has a mean KL divergence of 0.032 and 93% top-1
agreement on B200 and B300 (BF16 engine: 0.0020 and 98.3%); the perplexity is 45.0 to 45.1,
the same as the BF16 engine (45.05; Transformers 44.1). The loss is spread over all
projection kinds and is inherent to FP8 here: FP8 MLP projections alone give 0.023, FP8
weights alone (simulated in PyTorch) 0.016, FP8 activations alone 0.017, per-channel weight
scales 0.029, and smaller (clipped) input scales are worse. A planet-list chat answer
(32 greedy tokens) is the same as Transformers. A random-token prompt and a repeated-text
prompt decoded greedily until the 2048-token state is full (1548 steps each) give no
non-finite logit on B200 and B300.

The FP8 E2E cases (`tests/manifests/recurrentgemma-2b-it-fp8.json`) require the expected
answer, every native token within 4.0 logit of the BF16 Transformers top logit, and a mean KL
divergence of the engine below 0.1 along a 96-token teacher-forced continuation (FP8: 0.025 to
0.043 on B200 and B300; activation scales times 0.3: 1.8 to 2.0; times 0.1: 3.1 to 4.3).
NVFP4 was not measured.
