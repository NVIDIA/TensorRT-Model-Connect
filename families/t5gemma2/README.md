# T5Gemma 2

This family implements the text encoder and autoregressive decoder of
`google/t5gemma-2-1b-1b` through two TensorRT engines. Decoder self-attention
and cross-attention share projections and one joint softmax, as in the
checkpoint's Transformers reference. Local and global rotary frequencies,
query/key normalization, gated GELU, and four normalization sites per block
are preserved.

The initial profile supports one text request in bf16 (the default) or FP32, greedy decoding, and
one shared `max_sequence_length` of 2–512 tokens (default 64) for both engines.
The encoder accepts up to that many input IDs. The decoder reserves one slot
for its starting BOS token, so a length-64 bundle accepts at most 63 generated
tokens. An omitted generation budget is the smaller of 16 and that decoder limit.
The `text_continuation` request supplies encoder input; returned token IDs
contain decoder output without its starting BOS token. Image inputs,
sampling, quantization, dynamic KV caching, and parallel execution are
unsupported and rejected. The vision tower is not loaded by this text path.

Token-ID input is checked against the encoder profile before copying. Text
input is limited to 65,536 bytes, including whitespace, before copying or
tokenization; the resulting tokens must also fit the encoder profile. These
per-request limits bound preprocessing work on the loaded model. Deployment
scheduling and admission remain the caller's responsibility.

Each native pipeline instance admits one active call. Overlapping direct calls
are rejected before configuration validation, tokenization, or engine access.
Admission is released when the call returns or throws. Separate instances have
independent admission state. Calls through the public API retain its existing
per-model serialization.

Access to the gated checkpoint is required. The manifests pin its revision
and compare with the independent FP32 Transformers implementation: FP32 cases
require the same generated IDs and decoded text, bf16 cases require every
generated token to be within a logit margin of the reference's largest logit
given the same prefix. Generated bundles and evidence belong outside the
source tree.

## Precision

Engines build in bf16 by default; `--precision fp32` keeps the FP32 networks.
The bf16 engines keep the RMS-norm statistics, the attention scores, mask and
Softmax, and every engine input and output in FP32, so the runtime is
unchanged.

TensorRT 11.5, default 64-token profile, GPU time, bf16 against FP32
(B200 / B300): encoder 4.61 -> 1.62 / 4.47 -> 1.39 ms, decoder step
4.99 -> 1.80 / 4.88 -> 1.56 ms, a 16-token request 86 -> 32 / 85 -> 29 ms
(2.7x / 3.0x); the plans take 4.3 GiB instead of 8.6 GiB. Against the FP32
Transformers model on 24 held-out requests (cnn_dailymail articles, 768
teacher-forced decoder steps) KL is 9.6e-4, top-1 agreement 97.1%, and no
logit is non-finite.
