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

## FP8 quantization

`--precision bf16 --quantization fp8` quantizes the original checkpoint while
the engines are built; no FP8 weights are stored. Recipe (encoder-decoder
guideline, ModelOpt and Edge-LLM public recipes): every attention projection
(`q`, `k`, `v`, `o`, including the cross-attention keys and values that the
encoder engine computes) and the gated MLP (`wi_0`, `wi_1`, `wo`) of the 12
encoder and 12 decoder layers (216 projections) W8A8 with FP8 e4m3 weights
(one scale per output row, `amax / 448`, floor 2^-24) and static per-tensor
input scales (`max(abs(input)) / 448` over 48 cnn_dailymail sources of up to
512, 2,048 and 4,096 tokens and the model's own 64-token greedy outputs,
`calibrate_fp8_scales.py`, stored in `fp8_activation_scales.json`).
Projections that read the same tensor share one input scale. The embedding,
norms, relative position biases, attention products and softmax and the LM
head stay bf16.

TensorRT 11.4, FP8 against bf16: encoder 0.97x (B200 and B300), decoder step
1.02x, request (4,096-token source, 128 tokens) 1.02x; the plans take 381 MiB
instead of 595 MiB. On the held-out sources top-1 agreement is 99.3% and KL
0.0012 against the float32 model (bf16: 99.9%, 4e-5); 16 of 24 greedy
continuations are identical. No output is non-finite on random, repeated and
short sources. The FP8 E2E cases bound the logit gap at 2.0
(measured at most 0.10); with the activation scales multiplied by 0.1
or 0.3 the gap reaches 9.6 to 13.0 and up to 4.4.
