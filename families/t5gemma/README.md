# T5Gemma

This family supports [google/t5gemma-2b-2b-ul2-it](https://huggingface.co/google/t5gemma-2b-2b-ul2-it)
for `conditional_text_generation` through the TensorRT backend. Download the
checkpoint after obtaining access and install the dependencies in `requirements.txt`.

Build with `--precision bf16 --max-sequence-length 128` (the default precision) or
`--precision fp32`. The profile accepts one source of up to 128 tokens and up to 128
generated tokens, including EOS. Configure a different capacity from 1 to 512 at build
time. The runtime uses greedy decoding with a fixed-size KV cache. For instruction-tuned
use, render the checkpoint's chat template into the source text before passing it to the
task.

## Precision

The checkpoint is stored in bf16, and bf16 is the default. The bf16 engines keep the
RMS-norm statistics, the attention Softmax, the final logit soft-cap and the engine
inputs and outputs (including the cross-attention and self-attention caches) in FP32;
everything else runs in bf16. The FP32 build matches the FP32 Transformers model token
for token.

TensorRT 11.5, 128-token profile, GPU time of the encoder and of one decoder step,
bf16 against FP32 (B200 / B300): encoder 2.38 / 2.23 ms against 19.2 / 19.4 ms (8.1x /
8.7x), decoder step 3.73 / 3.29 ms against 4.53 / 4.41 ms (1.22x / 1.34x), a 128-token
request 1.25x / 1.38x; the plans take 11.5 / 10.4 GiB instead of 20.9 GiB. On 24
held-out chat requests (cnn_dailymail articles, 1,363 decoder steps, teacher-forced on
the FP32 model's greedy output) the bf16 build has a KL divergence of 3.3e-4 against the
FP32 model, top-1 agreement 99.2% and no non-finite logit.
