# Qwen2-Audio

[Qwen/Qwen2-Audio-7B-Instruct](https://huggingface.co/Qwen/Qwen2-Audio-7B-Instruct)
uses the C++ `trtmc::AudioTextToText` Task. Supply 16 kHz interleaved PCM and an
optional text instruction as ordered parts of a user message. Clips may be up
to 30 seconds each. The family uses greedy generation, with `max_new_tokens`
limiting the output within the bundle's context window. By default it uses up
to 128 output tokens.

Build a TensorRT BF16 bundle on one GPU with `family=qwen2_audio` and
`task=audio_text_to_text`. The family owns the Whisper-style frontend and audio
encoder, Qwen2 decoder, and ChatML tokenizer. Its E2E checks the generated
token IDs and text against the pinned Hugging Face Transformers checkpoint.
The test audio is listed in [ASSET_LICENSES.md](../../ASSET_LICENSES.md).
