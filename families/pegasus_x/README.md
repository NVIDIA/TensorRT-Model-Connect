# PEGASUS-X

The [google/pegasus-x-large](https://huggingface.co/google/pegasus-x-large)
checkpoint provides `conditional_text_generation` with the TensorRT backend.
It accepts source text or token IDs and generates a target using FP32 greedy
decoding. Every supplied token ID is attended, including PAD IDs. Token ID inputs
must include any desired source EOS framing. The runtime rejects source text over
256 KiB with `std::invalid_argument` before tokenization or EOS insertion.
After tokenization the runtime truncates token IDs to the configured source
capacity and preserves EOS at the end. Generation
returns token IDs including EOS when emitted and decoded text with special
tokens removed.

The family builds batch-one engines with independent source and target
capacities. Source capacity defaults to 1,024 tokens and may be set up to
16,384. The target limit is 256 new tokens. The encoder uses staggered local
blocks and global tokens. Encoder output and decoder self-attention caches stay on the GPU. The decoder
resets its cache at the start of each request. The checkpoint is a pretrained model, and its output quality varies
with the source.
