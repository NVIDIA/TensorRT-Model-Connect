# HyperCLOVAX

New bundles default to `text_continuation` v1.0. The explicit
`text_generation` build selector and existing bundles with that primary Task
remain usable through the original generation API and `trtmc run`. Both
bundle headers also expose `text_continuation` to the C11 and C++17 SDKs.
`trtmc run` accepts a raw UTF-8 prompt.
The public continuation Task accepts up to 64 KiB of UTF-8 per request or a
prepared prefix of token IDs. An empty sequence starts
with the checkpoint BOS. Each call starts with an empty KV cache and returns
only the generated IDs and their decoded text.

The family performs greedy FP32 decoding with one sequence and one device. The
default is 16 generated tokens. The prefix and output budget must fit the
bundle capacity (128 for the declared 14B profile). With no EOS override, the
checkpoint EOS and its single-token stop strings terminate generation. A
nonnegative `eos_token_id` replaces that set. The terminating token remains in
the returned IDs.
