# Youtu-LLM-2B text generation

The supported checkpoint is `tencent/Youtu-LLM-2B` at revision
`d69af0fc88814aafe7528eda55b63283c7790931`. The native profile runs
single-request greedy generation of raw prompts (no chat template) with an
fp16 (default) or FP32 TensorRT decoder that takes one token per step.

```sh
trtmc build Youtu-LLM-2B -o youtu-llm-2b.bundle --family youtu \
  --task text_generation --precision fp16 --max-sequence-length 128
trtmc run youtu-llm-2b.bundle --prompt "The capital of France is" --max-new-tokens 16
```

## Precision

`--precision fp16` (the default) stores the projection, embedding and LM head
weights and the KV cache in fp16 and runs the projections and attention
products in fp16. The residual stream, the RMS norms, rotary positions, the
attention scores and softmax, and the logits stay FP32. `--precision fp32`
builds the FP32 decoder (TF32 off), which matches FP32 Transformers.

TensorRT 11.5.0.63, default 256-token cache. Step: one runtime decoder step
(engine, logits to host, cache copy), positions 0 to 127. Quality: 40
WikiText-2 test passages of 128 tokens, fed one token per step without a BOS
token (as the runtime feeds raw prompts), against FP32 Transformers.

| GPU | Build | Plan | Step | Mean KL | Top-1 agreement | Perplexity |
|---|---|---|---|---|---|---|
| B200 | FP32 | 7.3 GiB | 3.44 ms | 0 | 100% | 262.97 |
| B200 | fp16 | 3.7 GiB | 2.59 ms (1.33x) | 2e-4 | 99.3% | 263.2 |
| B300 | FP32 | 7.3 GiB | 3.31 ms | 0 | 100% | 262.97 |
| B300 | fp16 | 4.1 GiB | 2.56 ms (1.30x) | 5e-4 | 98.8% | 263.1 |

FP32 Transformers perplexity on the same passages is 262.97. Transformers in
bf16 gives KL 0.006 on the same passages, fp16 1e-4. The largest projection
input of the FP32 model is about 1,400 (the down projection of layer 8), well
inside the fp16 range. No output was non-finite. The fp16 premerge case
matches the FP32 Transformers greedy tokens exactly.
