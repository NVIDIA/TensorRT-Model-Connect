# Zamba

This TensorRT family supports greedy text continuation for
[Zyphra/Zamba-7B-v1](https://huggingface.co/Zyphra/Zamba-7B-v1)
(`ZambaForCausalLM`). The family takes either a UTF-8 text prefix or token IDs
through the public `TextContinuation` Task. The build uses BF16 weights, one GPU,
one sequence at a time, and a fixed sequence capacity up to 4,096 tokens.

The engine uses one token step for both prompt ingestion and generation. It
keeps a convolution history and an FP32 recurrent state per Mamba v1 layer.
Hybrid layers share the transformer's weights and each use their own K/V cache.
The bundle contains the TensorRT plan, fixed state dimensions, and tokenizer.

The premerge case compares generated IDs and text against Hugging Face
Transformers for the pinned BF16 checkpoint.
