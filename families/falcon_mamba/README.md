# Falcon-Mamba

Falcon-Mamba exposes `text_continuation` v1.0 through the public C11 and C++17 SDKs. Rebuild older `text_generation` bundles. The native FP32 bundle accepts one raw UTF-8 or token-ID prefix and returns newly generated token IDs and their decoded text. An empty prefix starts at the bundle's BOS token.

Generation is greedy. Omitting `max_new_tokens` or supplying a nonpositive signed 32-bit value selects the default of 16, or one less than the bundle capacity when that is smaller. `eos_token_id` can override the bundle EOS. The convolution and state-space state start afresh for each request. The supported profile uses one device and one request at a time.
