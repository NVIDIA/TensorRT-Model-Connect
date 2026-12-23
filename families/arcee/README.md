# Arcee AFM-4.5B

The Arcee family serves `text_continuation` for
[arcee-ai/AFM-4.5B](https://huggingface.co/arcee-ai/AFM-4.5B) at revision
`e84d19711eca5817c1608cb344d931bf05c966dd`. Use a single TensorRT GPU and BF16
weights. The native runtime supports greedy continuation from text or token IDs
with a fixed KV cache. Text inputs use the checkpoint's ByteLevel BPE and BOS
template.

The builder owns bias-free grouped-query attention, YaRN rotary embeddings,
RMS normalization, and a squared-ReLU feed-forward network. Prefill works in
bounded chunks and the engine emits one vocabulary row per step.

The family E2E testcase uses the public C++ text continuation task and compares
the generated IDs and decoded text with the pinned Transformers reference.

## Quantization

`--quantization fp8` (with the default `bf16`) quantizes the q, k, v, o, up and down
projections of the 36 decoder layers from the original BF16 checkpoint at build time; no
FP8 checkpoint of AFM-4.5B is published. Weights are per-tensor FP8 (amax / 448, with a
floor of 2^-24) and are never stored. The static per-tensor activation scales come from
`fp8_activation_scales.json` (ModelOpt `FP8_DEFAULT_CFG`, max calibration on chat, code,
math and STEM samples; `calibrate_fp8_scales.py`). An input scale above 20x the median
of its kind is an outlier and stays BF16: only `down_proj` of layer 35 (215 of 216
projections are FP8). The embedding, the LM head, the norms and the attention products
are not quantized. The default stays `--quantization none`.

TensorRT 11.5, batch 1, 2048-token cache, the engine driven like the native runtime:

| GPU | Decode tok/s BF16 / FP8, 512-token context | Decode, 32-token context | 512-token prompt ms | Plan GiB |
|---|---|---|---|---|
| B200 | 231 / 250 (1.08x) | 268 / 294 (1.10x) | 31.8 / 28.8 (1.10x) | 8.61 / 4.97 |
| B300 | 226 / 261 (1.15x) | 263 / 307 (1.17x) | 32.4 / 30.6 (1.06x) | 8.61 / 4.97 |

Quality, teacher-forced on 32 WikiText-2 test passages of 256 tokens against
Transformers BF16 (B200; B300 differs by less than 0.001 KL and 0.3% top-1):

| Engine | KL mean | Top-1 agreement | Perplexity (Transformers 7.81) |
|---|---|---|---|
| BF16 | 0.0011 | 98.1% | 7.81 |
| FP8 | 0.0224 | 93.5% | 7.83 |

No non-finite logit. NVFP4 was measured and is not supported: with the MLP projections
in NVFP4 the decode is 1.07x faster than FP8 but the KL is 0.197 (8.8x FP8); with only
`up_proj` in NVFP4 it is 0.114 (5.1x FP8).
