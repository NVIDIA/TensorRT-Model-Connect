# T5Gemma 2

This family implements the text encoder and autoregressive decoder of
`google/t5gemma-2-1b-1b` through two TensorRT engines. Decoder self-attention
and cross-attention share projections and one joint softmax, as in the
checkpoint's Transformers reference. Local and global rotary frequencies,
query/key normalization, gated GELU, and four normalization sites per block
are preserved.

The initial profile supports one FP32 text request, greedy decoding, and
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

Access to the gated checkpoint is required. The manifest pins its revision
and compares native generated IDs and decoded text exactly with the
independent Transformers implementation. Generated bundles and evidence
belong outside the source tree.
