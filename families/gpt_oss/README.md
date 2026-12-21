# GPT-OSS text continuation

Builds advertise the public `text_continuation` v1.0 Task. C11 and C++17 callers can supply a Harmony-formatted UTF-8 prefix or the corresponding tokenizer IDs. Both return the generated suffix as text and token IDs. Existing `text_generation` bundles remain loadable.

Raw UTF-8 prefixes are limited to 256 KiB before tokenization. The bundle’s token capacity applies after prompt formatting and tokenization.

For one user message, set `use_chat_template=true` on a UTF-8 request to apply the checkpoint’s default Harmony template with medium reasoning effort. The one-turn helper rejects literal Harmony control tokens in user content. For conversations, tools, or a different reasoning effort, render the prefix with the checkpoint tokenizer and pass the text or IDs directly. When displaying a response in a chat application, use the Harmony final channel. [GPT-OSS model card](https://huggingface.co/openai/gpt-oss-20b/blob/6cee5e81ee83917806bbde320786a8fb61efebee/README.md)

Tensor-parallel bundles store one static decode engine per rank. The family selects the local rank, attaches its communicator and consumes a prefix one token at a time. The loader also accepts the earlier `dual_profile` header on those rank plans.
