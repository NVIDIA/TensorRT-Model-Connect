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
