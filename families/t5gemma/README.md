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

## FP8 quantization

`--precision bf16 --quantization fp8` quantizes the original checkpoint while the
engines are built; no FP8 weights are stored. Recipe (dense text and encoder-decoder
guidelines, ModelOpt and Edge-LLM public recipes; no official FP8 checkpoint exists):
every attention projection (`q`, `k`, `v`, `o`, including the cross-attention keys and
values that the encoder engine computes) and the gated MLP (`gate`, `up`, `down`) of the
26 encoder and 26 decoder layers (468 projections) W8A8 with FP8 e4m3 weights (one scale
per output row, `amax / 448`, floor 2^-24) and static per-tensor input scales
(`max(abs(input)) / 448` over 48 chat-template requests on cnn_dailymail articles of up
to 128 and 512 tokens and the model's own greedy outputs, `calibrate_fp8_scales.py`,
stored in `fp8_activation_scales.json`). Projections that read the same tensor share one
input scale and run as one GEMM. The embedding and tied LM head, norms, rotary
embeddings, attention products and Softmax stay bf16 (FP32 where the bf16 build uses
FP32).

TensorRT 11.5, 128-token profile, GPU time, FP8 against bf16 (B200 / B300): encoder
1.97 / 1.93 ms (1.21x / 1.16x), decoder step 2.74 / 2.52 ms (1.36x / 1.31x), a
128-token request 1.36x / 1.30x (1.70x / 1.80x against FP32); the plans take 7.4 /
6.3 GiB instead of 11.5 / 10.4 GiB. On the 24 held-out requests KL against the FP32
model is 0.0096 (bf16: 3.3e-4), top-1 agreement 97.1% (bf16: 99.2%), and no logit is
non-finite. The loss is spread over the model: leaving the encoder, the self-attention,
the cross-attention or the down projections in bf16 lowers the KL only to 0.0070 to
0.0089. The FP8 E2E cases bound the greedy logit gap (2.0, measured at most 0.22); with
the activation scales multiplied by 0.1 or 0.3 the teacher-forced KL rises to 12.0 and
1.4 and the E2E cases fail.
