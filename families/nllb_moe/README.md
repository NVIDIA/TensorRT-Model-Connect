# NLLB-MoE

This family implements `text_encoder_decoder_hidden_states` for
[facebook/nllb-moe-54b](https://huggingface.co/facebook/nllb-moe-54b) using
the TensorRT backend. It accepts separate source and decoder token ID sequences
with optional attention masks and returns their final hidden-state matrices.
The caller supplies all special tokens. Padding rows are preserved.

The builder uses the original sharded PyTorch checkpoint at FP32. Build and run
on a single GPU with room for the complete resident encoder and decoder plans.
The default build profile accepts up to 64 tokens on each axis with batch size
one. The decoder runs one causal forward pass for the supplied sequence.

Use the public C++ SDK with `trtmc::TextEncoderDecoderHiddenStates` to invoke the
bundle. The family E2E manifest pins the checkpoint revision and the SDK consumer
reads its exact source and decoder sequences from the recorded JSON fixture.
