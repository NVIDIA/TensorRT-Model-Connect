# T5Gemma

This family supports [google/t5gemma-2b-2b-ul2-it](https://huggingface.co/google/t5gemma-2b-2b-ul2-it)
for `conditional_text_generation` through the TensorRT backend. Download the
checkpoint after obtaining access and install the dependencies in `requirements.txt`.

Build with `--precision fp32 --max-sequence-length 128`. The profile accepts one
source of up to 128 tokens and up to 128 generated tokens, including EOS. Configure
a different capacity from 1 to 512 at build time. The runtime uses greedy decoding
with a fixed-size KV cache. For instruction-tuned use, render the checkpoint's chat
template into the source text before passing it to the task.
