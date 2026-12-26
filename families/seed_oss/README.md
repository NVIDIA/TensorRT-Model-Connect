# Seed-OSS

The Seed-OSS family provides greedy `text_continuation` for the
[NousResearch/Hermes-4.3-36B](https://huggingface.co/NousResearch/Hermes-4.3-36B)
checkpoint. Build one BF16 sequence on a single TensorRT device with a fixed KV
capacity of up to 4,096 tokens, including the input prefix and generated
tokens. The task accepts raw text or token IDs. To use a chat conversation,
format it with the checkpoint's chat template before passing the prefix.

The decoder projections run as BF16 GEMMs with FP32 accumulation, the GEMM that
Transformers runs; the LM head, the norms, SwiGLU and attention keep FP32 arithmetic.
TensorRT 11.5, batch 1, 4,096-token cache, against the former FP32 projection GEMMs:

| GPU | Decode tok/s, 512-token context | Decode, 32-token context | 512-token prompt ms | Plan GiB |
|---|---|---|---|---|
| B200 | 39.5 / 53.5 (1.36x) | 41.5 / 57.5 (1.38x) | 540 / 163 (3.3x) | 93.2 / 68.8 |
| B300 | 44.2 / 59.4 (1.34x) | 46.8 / 64.9 (1.39x) | 423 / 155 (2.7x) | 93.2 / 68.8 |

Teacher-forced on 32 WikiText-2 test passages of 256 tokens against Transformers BF16, the
KL stays at 0.0004 (top-1 agreement 98.7%, perplexity 4.59 for both).

## FP8 quantization

`--quantization fp8` (with the default `bf16`) quantizes the q, k, v, o, gate, up and down
projections of the 64 decoder layers from the original BF16 checkpoint at build time. No
ModelOpt FP8 or NVFP4 checkpoint of Hermes-4.3-36B is published; the community FP8 and NVFP4
exports use compressed-tensors with dynamic activations, which TensorRT cannot build.
Weights are per-tensor FP8 (amax / 448, with a floor of 2^-24) and are never stored. The
static per-tensor activation scales come from `fp8_activation_scales.json` (ModelOpt
`FP8_DEFAULT_CFG`, max calibration on chat, code, math and STEM samples rendered with the
chat template; `calibrate_fp8_scales.py`). An input scale above 20x the median of its kind
is an outlier and stays BF16: only `down_proj` of layer 60 (447 of 448 projections are
FP8, 255 FP8 GEMMs per profile after TensorRT fuses the projections that share an input).
The embedding, the LM head, the norms and the attention products are not quantized. The
default stays `--quantization none`.

TensorRT 11.5, batch 1, 4,096-token cache, the engine driven like the native runtime:

| GPU | Decode tok/s BF16 / FP8, 512-token context | Decode, 32-token context | 512-token prompt ms | Plan GiB |
|---|---|---|---|---|
| B200 | 53.5 / 76.3 (1.43x) | 57.5 / 84.2 (1.46x) | 163 / 122 (1.34x) | 68.8 / 37.1 |
| B300 | 59.4 / 75.9 (1.28x) | 64.9 / 83.8 (1.29x) | 155 / 115 (1.35x) | 68.8 / 37.1 |

Quality, teacher-forced on 32 WikiText-2 test passages of 256 tokens against
Transformers BF16 (B200; B300 differs by less than 0.0001 KL and 0.2% top-1):

| Engine | KL mean | Top-1 agreement | Perplexity (Transformers 4.59) |
|---|---|---|---|
| BF16 | 0.0004 | 98.7% | 4.59 |
| FP8 | 0.0050 | 96.5% | 4.61 |

No non-finite logit. NVFP4 was measured and is not supported: with the MLP projections in
NVFP4 (attention FP8) the decode is 1.08x to 1.12x faster than FP8 and the plan is 26.1
GiB, but the KL is 0.037 (7.5x FP8, top-1 agreement 91.5%, perplexity 4.77). With only
gate and up in NVFP4 (B200) the decode is 1.20x FP8 and the KL 0.028 (5.7x FP8).
