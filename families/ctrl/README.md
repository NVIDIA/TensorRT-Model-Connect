# Salesforce CTRL

The `ctrl` family runs [Salesforce/ctrl](https://huggingface.co/Salesforce/ctrl)
through the native `text_continuation` task on one TensorRT GPU in FP32.
The checkpoint uses control codes at the start of the prompt. For example,
`Wikipedia The llama is` asks for a continuation in the Wikipedia domain.

The builder reads the published PyTorch state dictionary with the
weight-only loader, validates tensor names and shapes, and builds one
strongly typed engine with separate prefill and one-token decode profiles.
The runtime handles the checkpoint's case-sensitive character BPE and the
fixed-capacity KV cache. Requests can provide UTF-8 text or token IDs.
The default cache capacity is 256 tokens. Set `--max-sequence-length`
when building a bundle for a different request length. Text requests are
limited to 1 MiB before tokenization.

The premerge tests compare native greedy token IDs and decoded text with
the pinned Transformers reference. They exercise text tokenization, direct
token IDs, and decode through the last cache row.
