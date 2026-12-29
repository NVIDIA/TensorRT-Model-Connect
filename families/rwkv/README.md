# RWKV

RWKV-4 exposes the `text_continuation` task. Rebuild bundles that declare
`text_generation`. The model accepts one UTF-8 prefix or a sequence of token
IDs per request. It resets the recurrent state for each request and returns
only the generated text and IDs, including the EOS ID if generated.

Single-GPU fp32 and fp16 bundles prefill in chunks and then decode one token
at a time. FP8 and tensor-parallel bundles use the one-token engine throughout.
Every layer keeps five fp32 state tensors. The premerge cases cover fp32 and
FP8 on one GPU with `RWKV/rwkv-4-169m-pile`. The fp32 TP4 case runs separately.

## Continuation

```sh
trtmc run rwkv-169m.bundle --prompt "The capital of France is" --max-new-tokens 10
trtmc run rwkv-169m.bundle --token-ids '[510,5347,273,6181,310]' --max-new-tokens 10
```

Omitting `max_new_tokens` uses 128. Setting it to zero returns empty text and
IDs. Sampling defaults to greedy decoding (`top_k=1`, `temperature=1`, `top_p=1`,
`min_p=0`). Negative `seed` and `eos_token_id` select the sampler default and
the bundle EOS. For text, `use_chat_template` defaults to false and
`enable_thinking` defaults to true where supported. Pass token IDs already
formatted and leave `use_chat_template` off.

RWKV decodes autoregressively (`generation_mode` defaults to `auto` and also
accepts `ar` and `autoregressive`). As before, it accepts a positive
`repetition_penalty` but samples unpenalized logits. The dataset runner can
pass `stop_on_boxed_answer` and a positive `stop_check_interval`. RWKV stops
at EOS or the token limit without checking for a boxed answer.

Chat clients may pass `system_prompt`, but RWKV does not insert it into the
prefix. Include any required instructions in the prompt itself.

The [C](tests/sdk_consumer.c) and [C++](tests/sdk_consumer.cpp) tests show
how to request a continuation and read its owned result after model release.
The result includes host timings in milliseconds for request setup (including
tokenization and state reset), prefill and decode. An empty continuation at
zero budget reports zero phase timings.

The benchmark worker used to treat an explicit `max_new_tokens=0` as a
128-token budget. With a rebuilt bundle, it returns zero tokens. Omit the
limit to keep the worker's 128-token default. The dataset runner has its own
default of 12000. It now accepts `--max-new-tokens 0` and `--top-k 0`.
With the other sampling defaults, `top_k=0` still selects greedy decoding.
Negative limits and negative `top_k` values fail.

## Quantization

`quantization=fp8` (fp16 precision, tensor parallel size 1) quantizes the
original checkpoint at build time for `rwkv-4-169m-pile`, `rwkv-4-430m-pile` and
`rwkv-4-1b5-pile`. The seven projections of every layer except the last
(attention key, value, receptance, output; feed-forward key, receptance, value)
run as FP8 GEMMs: per-tensor weight scale amax / 448, static activation scales
from `fp8_activation_scales.json`, fp16 Dequantize. The last layer, embedding,
`lm_head` and norms stay fp16, the WKV state fp32. On TensorRT 11.4, batch 1, a
decode step is 1.20x to 1.41x faster than fp16 in the engine (CUDA graph) and
1.12x to 1.14x in the native runtime; the plan is 24% to 41% smaller. The
premerge case `rwkv-169m-fp8` covers the FP8 bundle.

### NVFP4

NVFP4 was measured as GEMM timing only and is not shipped. No NVFP4 engine of
the model was built, so there is no quality or NaN measurement. The benchmark is
a chain of the family's projection widths with random weights, one row (M = 1,
as in decode), NVFP4 weights and FP4 activations quantized at run time, CUDA
graph, TensorRT 11.4.

| Widths | GPU | fp16 ms | FP8 ms | NVFP4 ms | NVFP4 vs FP8 | NVFP4 vs fp16 |
|---|---|---|---|---|---|---|
| 169m (12 layers, 768 / 3072) | B200 | 0.279 | 0.201 | 0.250 | 0.80x | 1.12x |
| 169m | B300 | 0.243 | 0.171 | 0.237 | 0.72x | 1.03x |
| 3B (32 layers, 2560 / 10240) | B200 | 1.912 | 1.226 | 1.080 | 1.14x | 1.77x |
| 3B | B300 | 1.529 | 1.085 | 1.066 | 1.02x | 1.43x |

Reasons:

- Speed: at the 169m widths NVFP4 is slower than FP8 (0.72x to 0.80x). Only at
  the 3B widths is it faster than FP8 (1.02x to 1.14x), and the family cannot
  load the 3B checkpoint (it is sharded, and the loader reads one
  `pytorch_model.bin`). The FP8 GEMV reads weights at only 2 to 3 TB/s, so
  decode is not weight-bandwidth bound and 4-bit weights save little.
- Quality: FP8 already costs KL 0.007 to 0.013 against the PyTorch model on
  these small models; NVFP4 quality was not measured.
