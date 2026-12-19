# Mamba-2

The [whiff-mamba2-50M-v0.1 checkpoint](https://huggingface.co/limloop/whiff-mamba2-50M-v0.1)
uses a standalone Mamba-2 decoder with an untied language head.
The TensorRT bundle exposes greedy FP32 text continuation through the C and
C++ SDKs for one text or token prefix at a time.

The decoder consumes both the prefix and generated tokens one token at a
time. Every request starts with zeroed convolution and SSM states.
Pass a raw prefix or render any chat template before calling the task.
Set `max_new_tokens` to control output length within the bundle's sequence
limit.

The premerge cases compare English and Russian continuations against
Hugging Face Transformers, including native tokenization, generated IDs and text.

## Quantization

The family builds FP32 only; FP8 and NVFP4 are not used and were not measured.
The supported checkpoint has 50M parameters: 20 Mamba-2 layers with hidden
size 512 (about 0.85M projection weights per layer) and an untied 32,064-token
embedding and head. Decoding runs one token per step, so each step is a chain of
small matrix-vector products, the causal convolution and the SSM state update,
and is bound by kernel launches, not by weight reads. The family requires an
FP32 checkpoint and a bounded recurrent state, so larger Mamba-2 checkpoints
(for example the 7B BF16 ones) are refused and are not a reason to add FP8
here. The recurrent SSM state and the time-step math stay FP32 in any case.
