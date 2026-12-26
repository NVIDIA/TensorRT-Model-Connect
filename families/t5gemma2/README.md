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
sampling, quantization other than FP8 (below), dynamic KV caching, and
parallel execution are unsupported and rejected. The vision tower is not loaded by this text path.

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

## FP8 quantization

`--precision bf16 --quantization fp8` quantizes the original checkpoint while the
engines are built; no FP8 weights are stored. Recipe (ModelOpt MLP-only recipe for
dense text models; no official FP8 checkpoint exists): the gated MLP (`gate`, `up`,
`down`) of the 26 encoder and 26 decoder layers (156 projections) W8A8 with FP8 e4m3
weights (one scale per output row, `amax / 448`, floor 2^-24) and static per-tensor
input scales (`max(abs(input)) / 448` over 48 requests on cnn_dailymail articles of up
to 64 and 512 tokens and the model's own greedy outputs, `calibrate_fp8_scales.py`,
stored in `fp8_activation_scales.json`). `gate` and `up` share one input scale and run
as one GEMM. The attention projections, the embedding and tied LM head, norms, rotary
embeddings, attention products and Softmax stay bf16 (FP32 where the bf16 build uses
FP32): quantizing the attention projections too raised the KL from 0.0057 to 0.0073 with
no further speedup.

TensorRT 11.5, 64-token profile, FP8 against bf16 (B200 / B300): decoder step
1.49 / 1.45 ms (1.21x / 1.07x), encoder 1.32 / 1.39 ms (1.25x / 1.01x), a 16-token
request 26.7 / 28.2 ms (1.20x / 1.02x wall time, 1.21x / 1.07x GPU time); the plans
take 3.2 GiB instead of 4.3 GiB. On the 24 held-out requests KL against the FP32 model
is 0.0057 (bf16: 9.6e-4), top-1 agreement 93.4% (bf16: 97.1%), and no logit is
non-finite. The FP8 E2E cases bound the greedy logit gap (1.0, measured at most 0.28);
with the activation scales multiplied by 0.1 or 0.3 the gap reaches 1.8 to 9.8 and the
E2E cases fail.
