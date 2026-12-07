# LongT5 Scientific Simplification

The `longt5` family provides `conditional_text_generation` for
[pszemraj/long-t5-tglobal-base-sci-simplify](https://huggingface.co/pszemraj/long-t5-tglobal-base-sci-simplify).
It uses the published FP32 safetensors and tokenizer.

The runtime supports batch-one, single-GPU greedy decoding. The encoder
supports up to 4,096 input tokens including the tokenizer's EOS. The decoder
produces up to 1,024 tokens. Both limits also respect the requested
`max_sequence_length`. Text requests use the bundled Unigram tokenizer.
Token-ID requests supply the complete token sequence directly.

The encoder recomputes transient-global block aggregates at each layer and
projects the final hidden states into cross-attention keys and values once
per request. The decoder maintains a separate self-attention cache for each
layer. Generation uses the request's token cap and stops at EOS.

## Precision

The engines build in bf16 by default; `--precision fp32` builds the float32
engines. In bf16 the weights, projections, attention, GELU and the residual
stream run in bf16; the RMS-norm statistics, the engine inputs and outputs
(cross-attention keys and values, the self-attention cache and the logits)
stay float32, so the runtime is the same for both precisions. fp16 is
refused: the encoder's feed-forward activations overflow it (the fp16 engine
returned non-finite logits).

TensorRT 11.4, 4,096-token source and 128 generated tokens:

| GPU | Measure | fp32 | bf16 (default) |
|---|---|---|---|
| B200 | encoder | 27.5 ms | 3.70 ms |
| B200 | decoder step | 2.28 ms | 1.89 ms |
| B200 | request | 319 ms | 246 ms |
| B300 | encoder | 24.5 ms | 3.55 ms |
| B300 | decoder step | 2.21 ms | 1.78 ms |
| B300 | request | 308 ms | 231 ms |

The two plans take 595 MiB instead of 1,178 MiB. On 24 held-out WikiText-2
test sources (1,131 teacher-forced target positions, against the float32
Transformers model) the bf16 engines have top-1 agreement 99.9% and KL 4e-5;
23 of 24 greedy continuations are identical. The bf16 E2E cases bound the gap
between the reference's top logit and each generated token's logit at
1.0 (measured at most 0.03).
