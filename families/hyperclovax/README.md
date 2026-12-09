# HyperCLOVAX

The native Task is `text_continuation` v1.0. Rebuild older `text_generation`
bundles for the C11 or C++17 SDK. `trtmc run` accepts a raw UTF-8 prompt.
SDK callers can also provide the prefix as token IDs. An empty sequence starts
with the checkpoint BOS. Each call starts with an empty KV cache and returns
only the generated IDs and their decoded text.

The family performs greedy FP32 decoding with one sequence and one device. The
default is 16 generated tokens. The prefix and output budget must fit the
bundle capacity (128 for the declared 14B profile). With no EOS override, the
checkpoint EOS and its single-token stop strings terminate generation. A
nonnegative `eos_token_id` replaces that set. The terminating token remains in
the returned IDs.
