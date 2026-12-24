# GPT-J

The family builds EleutherAI GPT-J as a single TensorRT decoder with a
family-owned byte-level BPE tokenizer. The `text_continuation` v1.0 Task accepts
raw UTF-8 or checkpoint token IDs and returns the generated suffix and decoded
text. Empty prefixes start with the checkpoint BOS. The default output budget
is 16 tokens. A negative EOS override selects the checkpoint EOS. Decoding is
greedy and has no chat template. Valid temperature, top-p, min-p and seed
settings keep the original argmax scores when top-k is one. Earlier `text_generation` bundles and their
native generation interface remain usable.

The `EleutherAI/gpt-j-6b` profile uses a 128-position cache. It checks partial
rotary embeddings and the complete greedy continuations from two distinct
prompts plus a repeat against the original FP32 Transformers checkpoint. The
public C11 and C++17 clients compare every returned ID and the decoded text.

## Precision

The default build is fp16 (`--precision fp16`); `bf16` and `fp32` are also
accepted. In fp16 the weights, the projections, the rotary positions, GELU and
the language head run in fp16. The residual stream, the layer norms, the
attention scores and softmax, the KV cache and the logits stay float32, so the
runtime is the same for every precision.

TensorRT 11.5, one decode step at 128 cached rows (256-row cache):

| Build | B200 | B300 | Plan |
|---|---|---|---|
| fp32 | 5.75 ms | 5.69 ms | 23,084 MiB |
| fp16 | 3.55 ms (1.62x) | 3.45 ms (1.65x) | 11,544 MiB |

Against the FP32 Transformers model on 4,096 next-token positions of WikiText-2
test text, fp16 has KL 1.0e-5 (B200) and 1.6e-5 (B300), top-1 agreement 99.7% to
99.8% and perplexity 14.020 / 14.018 against 14.020; no output is non-finite.
bf16 is as fast (3.49 / 3.62 ms) but less exact (KL 3.5e-4, top-1 97.5%).
The fp16 E2E case bounds every generated token at 1.0 logit below the FP32
model's top logit.

## FP8 quantization

`--precision fp16 --quantization fp8` quantizes the original checkpoint while
the engine is built; no FP8 weights are stored. Recipe (dense-LLM guideline,
ModelOpt and Edge-LLM public recipes): the query, key and value projections and
`mlp.fc_in` / `mlp.fc_out` of the 28 blocks are W8A8 with FP8 e4m3 weights (one
scale per tensor, `amax / 448`, floor 2^-24) and static per-tensor input scales
(ModelOpt `FP8_DEFAULT_CFG` max calibration over 256 windows of 256 tokens of
WikiText-2 training text, `calibrate_fp8_scales.py`, stored in
`fp8_activation_scales.json`). The attention output projection, the
embeddings, the norms, the float32 attention and KV cache and the language head
are not quantized. The FP8 Dequantize layers and the GEMM are float32: with
fp16 Dequantize layers the unscaled `mlp.fc_out` result overflows fp16 and
every logit was non-finite.

TensorRT 11.5, one decode step at 128 cached rows (256-row cache):

| Build | B200 | B300 | Plan |
|---|---|---|---|
| fp16 | 3.55 ms | 3.45 ms | 11,544 MiB |
| FP8 | 2.74 ms (1.30x) | 2.46 ms (1.40x) | 6,621 MiB |

On the same 4,096 WikiText-2 test positions FP8 has KL 0.0054 (B200) and
0.0055 (B300) against the FP32 Transformers model, top-1 agreement 96.3% /
95.7%, perplexity 14.000 / 14.013 against 14.020; no output is non-finite.
The plan has 168 FP8 layers. The FP8 E2E case bounds every generated token at
1.5 logits below the FP32 model's top logit; it measures 0 on B200 and B300
(every token equals the FP32 greedy token), and builds with the activation
scales multiplied by 0.1 or 0.3 fail it (largest gap 16.2 and 5.1 on B300).

NVFP4 is not shipped. With `mlp.fc_in` / `mlp.fc_out` in NVFP4 and the query,
key and value projections in FP8, a decode step takes 2.47 ms (B200) and
2.41 ms (B300), 1.0x to 1.1x of FP8, but the KL is 0.042 to 0.044 (about 8x
the FP8 KL), top-1 agreement 89% to 90% and perplexity 14.47 to 14.59.
