# Bamba hybrid decoder token features

This family builds `ibm-ai-platform/Bamba-9B-v1` at revision
`50ec8766310eae056e05e42ba70df45645912e1e` for `text_to_token_features`,
FP32, one sequence, and one GPU. It implements all 32 hybrid decoder blocks:
29 Mamba state-space mixers and attention at layers 9, 18, and 27,
with every SwiGLU feed-forward block and final RMS normalization.
The native Mamba graph includes causal depthwise convolution, learned
positive time steps, the full state recurrence, D skip connections,
gating before RMS normalization, and the output projection. Attention uses
grouped KV heads and rotary positions on the first half of each head.

Transformers 5.16.1 is required: its default rotary implementation honors
Bamba’s half-head rotary factor. The 5.2 implementation computes full-head
frequencies despite the same configuration.

The recurrence runs as a TensorRT loop. Its state starts at zero for each
request; state/KV reuse and generation are outside this feature slice.
Inputs are exact unpadded token IDs and contiguous positions from zero.
Every supplied ID is valid, including zero. The default profile spans
1 through 64 tokens and returns a 4096-dimensional row per token.

The direct test compares the FP32 engine to the pinned Transformers 5.16.1
`BambaModel` loaded in FP64. The higher-precision reference limits projection
rounding before large terms cancel in adjacent residual blocks. The comparison
uses `atol=0.001` and `rtol=0.0001` at lengths 1, 5, 13, 32, and 64, then
repeats a short request.
A separate small hybrid fixture checks the same native Task and recurrence
across several reference chunk boundaries; it is not checkpoint qualification.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/bamba/tests --e2e-model bamba -q
```

Set `TRTMC_BAMBA_MODEL_DIR` to the pinned checkpoint directory,
`TRTMC_BINARY` to `trtmc`, and `TRTMC_RUNTIME_ROOT` to the native build directory.

## Quantization

`--quantization fp8` (with `--precision fp32`) quantizes the checkpoint while
the engine is built (no FP8 checkpoint of Bamba-9B is published; FP8 weights are
never stored). The recipe follows the published FP8 recipe of NVIDIA's hybrid
Mamba2 models (Nemotron-H): the Mamba `in_proj` and `out_proj` and the
feed-forward `gate_proj`, `up_proj` and `down_proj` of every layer become FP8
GEMMs (W8A8, per-tensor weight scale `amax / 448`, static per-tensor activation
scales). The attention projections, the causal convolution, the state
recurrence, the norms and the embedding stay FP32, and so do 7 projections whose
inputs are more than 20 times the median of their kind (`out_proj` of layer 8
and `down_proj` of layers 18, 26, 27, 29, 30 and 31). The activation scales in
`fp8_activation_scales.json` come from ModelOpt `FP8_DEFAULT_CFG` max
calibration (`calibrate_scales.py`, 512 windows of at most 64 tokens of
Nemotron post-training text); another checkpoint is refused. The default stays
`--quantization none`.

TensorRT 11.5, one sequence, engine time per request; quality on 64 held-out
64-token text windows (4,096 positions) against Transformers FP32, with the
next-token distributions from the checkpoint's language-model head:

| Build | GPU | 64 tokens ms | 13 tokens ms | 1 token ms | Plan GiB | KL | Top-1 | Perplexity |
|---|---|---|---|---|---|---|---|---|
| FP32 | B200 | 38.8 | 19.1 | 16.6 | 34.5 | < 1e-8 | 100% | 5.221 |
| FP8 | B200 | 12.3 | 6.8 | 4.8 | 11.5 | 3.2e-3 | 98.8% | 5.239 |
| FP32 | B300 | 36.9 | 18.6 | 16.3 | 34.5 | < 1e-8 | 100% | 5.221 |
| FP8 | B300 | 11.2 | 6.4 | 4.6 | 11.5 | 3.2e-3 | 98.8% | 5.239 |

Transformers FP32 perplexity on the same tokens is 5.221. FP8 is 3.2x faster on
B200 and 3.3x on B300; no feature was non-finite. The FP8 E2E case encodes an
English passage and checks the mean per-token cosine to the FP64 features and
the next-token KL. NVFP4 for the same projections was measured and is not
offered: the KL is 7 times the FP8 KL (0.023) at the same speed.
