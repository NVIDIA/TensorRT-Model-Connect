# Granite 4.0 Hybrid

This family runs `text_continuation` for [Granite 4.0 H 350M](https://huggingface.co/ibm-granite/granite-4.0-h-350m)
with TensorRT in BF16 or FP32 on one GPU. It supports the checkpoint's dense shared MLP, Mamba-2 layers with one state
group, and grouped-query attention without positional embeddings. It accepts a text prefix or a prefix of token IDs.

The bundle owns a single-token TensorRT engine for prefill and decode. The runtime appends attention keys and values
and advances convolution and SSM state after each token. The combined prompt and generation budget must fit the
bundle's configured sequence length. The default build capacity is 4,096 tokens.

The family's E2E cases exercise text tokenization and greedy generation against the pinned Transformers reference.
