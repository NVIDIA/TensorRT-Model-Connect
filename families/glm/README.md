# GLM

The family runs decoder-only GLM checkpoints through `text_continuation` v1.0. A request supplies raw text or a pretokenized prefix. The result owns the newly generated token IDs, decoded text and setup, prefill and decode timings. The decoder includes the selected EOS token in the generated IDs. Older `text_generation` bundles require rebuilding.

Raw UTF-8 prefixes are limited to 256 KiB before tokenization. The bundle’s token capacity applies after prompt formatting and tokenization.

The pinned `THUDM/glm-4-9b-hf` checkpoint is a base model with no chat template. Other bundles can use the family’s existing single-prompt template handling through `use_chat_template` and `enable_thinking`. Supply preframed token IDs without requesting another template. The original sampler accepts temperature, top-k, top-p, min-p and a signed seed. The default is greedy. A nonpositive generation budget selects 128 tokens, with decoding bounded by the cache. `eos_token_id`, `stop_on_boxed_answer` and `stop_check_interval` retain their existing behavior.

The two single-device manifests use FP16 engines and the original FP32 Transformers reference. The third uses a two-rank FP32 bundle. Each rank loads the same bundle and submits the same request through the C11 or C++17 SDK. The bundle retains its rank-specific TensorRT plans and communicator lifetime.
