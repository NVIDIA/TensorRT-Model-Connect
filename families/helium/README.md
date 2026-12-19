# Helium

This family builds the [Helium-1 Preview 2B](https://huggingface.co/kyutai/helium-1-preview-2b) checkpoint for the `text_continuation` task on TensorRT. It supports BF16, one GPU, batch size one, and a fixed KV cache of up to 4,096 tokens.

Use raw text or token IDs as a prefix and set `max_new_tokens` for greedy continuation. The model is a multilingual base decoder. Text inputs use the checkpoint's Unigram tokenizer and BOS template. Token-ID inputs are used as supplied. Output ends at EOS or the token limit.

The checkpoint is licensed under CC BY 4.0 and is obtained separately.
