# Falcon-Mamba

Falcon-Mamba exposes `text_continuation` v1.0 through the public C11 and C++17 SDKs. Rebuild older `text_generation` bundles. The native FP32 bundle accepts one raw UTF-8 or token-ID prefix and returns newly generated token IDs and their decoded text. An empty prefix starts at the bundle's BOS token.

Generation is greedy. Omitting `max_new_tokens` or supplying a nonpositive signed 32-bit value selects the default of 16, or one less than the bundle capacity when that is smaller. `eos_token_id` can override the bundle EOS. The convolution and state-space state start afresh for each request. The supported profile uses one device and one request at a time.

## FP8 quantization (not shipped)

`--quantization` accepts only `none`, and FP8 was not measured. The supported
checkpoint is a tiny randomly initialized test model (about 1.0M parameters):
its GEMMs are a few rows and columns wide, so a decode step is launch
overhead, and FP8 quality on random weights would say nothing about a trained
Falcon-Mamba model. The per-token work of a Mamba layer is also largely the
depthwise convolution and the selective state update, which FP8 GEMMs do not
cover. No FP8 or NVFP4 checkpoint of this model is published. FP8 should be
studied together with support for a full-size checkpoint.
