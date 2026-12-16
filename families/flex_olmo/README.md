# FlexOlmo

The `flex_olmo` family implements raw, greedy `text_continuation` for
[allenai/FlexOlmo-7x7B-1T](https://huggingface.co/allenai/FlexOlmo-7x7B-1T).
It uses a single GPU with the checkpoint's FP32 weights and supports batch
size one, all-expert routing, equal query and KV head counts, and unscaled
rotary positions. The native Task accepts plain text and token ID prefixes.

The bundle contains one strongly typed TensorRT engine per decoder block and
one output projection engine. All engines are resident for inference. Token
embedding lookup is on the host, while the decoder cache and all transformer
and output projection operations are on the GPU.

The pinned test manifest exercises the native Task and CLI against the
Transformers FP32 eager reference using exact continuation token IDs.
