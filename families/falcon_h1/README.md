# Falcon-H1

Falcon-H1 exposes `text_continuation` v1.0 for a single UTF-8 or token-ID prefix. For the Tiny-90M-Instruct checkpoint, callers can apply its chat template before passing the formatted prefix to the Task. The family’s native decoder runs raw greedy continuation and returns only the new token IDs and decoded text. Rebuild older `text_generation` bundles for this Task.

Raw UTF-8 prefixes are limited to 256 KiB before tokenization. The bundle’s token capacity still applies to both raw text and prepared token IDs.

Omitting `max_new_tokens` or supplying a nonpositive signed 32-bit value selects the default of 16. The checkpoint’s configured EOS IDs end generation, and supplying `eos_token_id` replaces that stop list for the request. An empty prefix starts at the model’s BOS token. Attention caches, recurrent tensors and positions start afresh for each request.
