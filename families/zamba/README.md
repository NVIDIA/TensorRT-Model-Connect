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

## Performance

The engine is built at TensorRT builder optimization level 3. Against level 1
(TensorRT 11.5, `max_sequence_length` 4096, one decode step at position 64,
same-job medians), the step takes 8.39 -> 7.61 ms on B200 and 7.53 -> 7.10 ms
on B300, and a request with a 32-token prompt and 128 new tokens decodes 117 ->
128 tokens/s (B200) and 128 -> 135 tokens/s (B300). The logits do not move:
held-out KL to Transformers BF16 is 0.0010 at both levels. The build takes
about 20 s longer.
