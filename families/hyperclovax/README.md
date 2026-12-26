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
