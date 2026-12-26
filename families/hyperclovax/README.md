# HyperCLOVAX

Text generation for `naver-hyperclovax/HyperCLOVAX-SEED-Think-14B` (HyperCLOVA X SEED 14B
Think Model License Agreement) on one TensorRT device: GQA attention, post-normalized residual
branches and MuP scaling, greedy decoding one token at a time with an FP32 KV cache of a
fixed capacity (default 256 tokens).

## Precision

The checkpoint stores BF16 values as FP32. The default `bf16` build keeps the embedding and
the q, k, v, o, gate, up and down projections as BF16 and runs the projections as BF16 GEMMs
with FP32 accumulation; the LM head, the norms, attention and the KV cache keep FP32. The
former full-FP32 build stays available with `--precision fp32`.

TensorRT 11.5, batch 1, 1,024-token cache, the engine driven one token at a time like the
native runtime:

| GPU | Decode tok/s FP32 / BF16 | 512-token prompt ms | Plan GiB |
|---|---|---|---|
| B200 | 81.2 / 115.1 (1.42x) | 6,250 / 4,403 (1.42x) | 54.9 / 28.7 |
| B300 | 81.3 / 122.7 (1.51x) | 6,255 / 4,123 (1.52x) | 54.9 / 28.7 |

Teacher-forced on 32 WikiText-2 test passages of 256 tokens against Transformers FP32, the
bf16 build has KL 0.0001 and top-1 agreement 99.5% (perplexity 12.93 for both); Transformers
in BF16 itself is at KL 0.0007 and 98.1%. The greedy tokens of the E2E prompts are unchanged.

## FP8 quantization

`--quantization fp8` (with the default `bf16`) quantizes the q, k, v, o, gate, up and down
projections of the 38 decoder layers from the original checkpoint at build time. No ModelOpt
FP8 or NVFP4 checkpoint of HyperCLOVAX-SEED-Think-14B is published. Weights are per-tensor
FP8 (amax / 448, with a floor of 2^-24) and are never stored. The static per-tensor activation
scales come from `fp8_activation_scales.json` (ModelOpt `FP8_DEFAULT_CFG`, max calibration on
chat, code, math and STEM samples rendered with the chat template; `calibrate_fp8_scales.py`).
An input scale above 20x the median of its kind would stay BF16; this checkpoint has none,
so all 266 projections are FP8 (152 FP8 GEMMs after TensorRT fuses q, k, v and gate, up). The
embedding, the LM head, the norms, attention and the KV cache are not quantized. The default
stays `--quantization none`.

TensorRT 11.5, batch 1, 1,024-token cache, the engine driven one token at a time like the
native runtime:

| GPU | Decode tok/s BF16 / FP8 | 512-token prompt ms | Plan GiB |
|---|---|---|---|
| B200 | 114.4 / 154.8 (1.35x) | 4,428 / 3,259 (1.36x) | 28.7 / 16.3 |
| B300 | 124.1 / 165.8 (1.34x) | 4,080 / 3,039 (1.34x) | 28.7 / 16.3 |

Quality, teacher-forced on 32 WikiText-2 test passages of 256 tokens against Transformers
FP32 (B200; B300 differs by less than 0.0002 KL and 0.4% top-1):

| Engine | KL mean | Top-1 agreement | Perplexity (Transformers 12.93) |
|---|---|---|---|
| BF16 | 0.0001 | 99.5% | 12.93 |
| FP8 | 0.0155 | 94.7% | 13.00 |

No non-finite logit. The loss is spread over all projection kinds and layers and is not
clipping: larger activation scales or per-channel weight scales do not lower it. Keeping the
down projections in BF16 gives KL 0.0104 at 141.6 tok/s on B200 (1.24x BF16).

NVFP4 was measured and is not supported: with the MLP projections in NVFP4 (attention FP8)
the decode is 1.07x / 1.03x FP8 on B200 / B300 and the plan 12.2 GiB, but the KL is 0.127
(8.2x FP8, top-1 85.7%, perplexity 13.37). With only gate and up in NVFP4 the decode is 1.09x
/ 1.06x FP8 and the KL 0.081 (5.2x FP8).
