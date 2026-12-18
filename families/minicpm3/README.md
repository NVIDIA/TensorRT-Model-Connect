# MiniCPM3-4B text generation

The supported checkpoint is `openbmb/MiniCPM3-4B` at revision
`d6b14ddaefdb11c624dd75c3c779549bc90b08cb`. The native profile supports
single-request FP32 TensorRT greedy generation for raw prompts.

Raw UTF-8 prefixes are limited to 256 KiB before tokenization. The bundle’s token capacity still applies to both raw text and prepared token IDs.

Select `text_continuation` v1.0 in the C11 or C++17 SDK. A raw UTF-8 prompt
uses the bundle tokenizer. A prefix supplied as token IDs bypasses tokenization.
An empty token sequence starts at the checkpoint BOS. The result owns the
generated IDs (including an emitted EOS) and decoded text. Decoding defaults
to 16 target tokens and stops at any configured checkpoint EOS, or at an
explicit `eos_token_id`. The prefix and requested continuation must fit in
the bundle's sequence capacity. Rebuild older `text_generation` bundles.

In a TensorRT and CUDA environment with Model Connect installed, run

```sh
hf download openbmb/MiniCPM3-4B --revision d6b14ddaefdb11c624dd75c3c779549bc90b08cb --local-dir minicpm3-4b
trtmc build minicpm3-4b -o minicpm3-4b.bundle --family minicpm3 \
  --task text_continuation --precision fp32 --max-sequence-length 128
trtmc run minicpm3-4b.bundle --prompt "The capital of France is" --max-new-tokens 16
```

The checkpoint's Python reference uses Transformers 4.41.2. Prepare the
isolated reference with the repository pipeline setup step and
`MODEL=minicpm3` before selecting the family E2E test. Cache the pinned Hub
snapshot first. The E2E test trusts the contents of that local Hub cache.
The isolated reference stages allowlisted files with size bounds before
parsing metadata or loading code. It compares any `TRTMC_MINICPM3_MODEL_DIR`
override against the cached snapshot byte for byte. The cache contents
must come from the pinned Hub revision for the parity result to apply.
Both the reference and native builder use the private staged copy.
