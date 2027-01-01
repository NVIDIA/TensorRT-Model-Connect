# NLLB-MoE

This family implements `text_encoder_decoder_hidden_states` for
[facebook/nllb-moe-54b](https://huggingface.co/facebook/nllb-moe-54b) using
the TensorRT backend. It accepts separate source and decoder token ID sequences
with optional attention masks and returns their final hidden-state matrices.
The caller supplies all special tokens. Padding rows are preserved.

The builder reads the original sharded FP32 PyTorch checkpoint. Build and run
on a single GPU with room for the complete resident encoder and decoder plans.
The default build profile accepts up to 64 tokens on each axis with batch size
one. The decoder runs one causal forward pass for the supplied sequence.

## Precision

The default build is fp16: the attention projections, the dense feed-forward
layers and every expert run with fp16 weights. The residual stream, all layer
norms, the router (as in the checkpoint's `router_dtype`), the attention mask
and softmax, and the expert mixing stay FP32, and the stage inputs and outputs
stay FP32, so the runtime is the same for both precisions. `--precision fp32`
builds the previous all-FP32 engine; its 205 GiB of plans need a GPU with more
memory than a B200.

TensorRT 11.5.0.63, GPU time of one request (encoder and decoder stages, median
of 25 runs) and plan size:

| GPU | Build | 6 source / 4 decoder tokens | 64 / 64 tokens | Plans |
|---|---|---|---|---|
| B300 | fp32 | 103.6 ms | 205.7 ms | 205.0 GiB |
| B300 | fp16 | 20.1 ms (5.2x) | 24.1 ms (8.5x) | 102.5 GiB |
| B200 | fp32 | does not fit | does not fit | 205.0 GiB |
| B200 | fp16 | 20.0 ms | 25.7 ms | 102.5 GiB |

Quality against the FP32 Transformers model on 14 inputs (the two E2E fixtures
and 12 held-out sentence pairs in 9 languages), both GPUs: mean relative L2 of
the hidden states 0.0016 to 0.0020, largest 0.012, largest row error 0.055,
lowest row cosine 0.9986, no non-finite value. Next-token logits from the
decoder states and the tied embedding (261 decoder positions, B200): mean KL
3e-6 and the same top-1 token at every position.

Use the public C++ SDK with `trtmc::TextEncoderDecoderHiddenStates` to invoke the
bundle. The family E2E manifest pins the checkpoint revision and the SDK consumer
reads its exact source and decoder sequences from the recorded JSON fixture.
