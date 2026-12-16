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

BF16 bundles run every projection of the audio encoder, the projector and the
decoder, and the output head, as BF16 GEMMs with FP32 accumulation, like the
Transformers BF16 model; projection biases, normalization statistics, attention
scores and the SwiGLU product stay FP32. With TensorRT 11.4 this takes the
encoder from 49.9 to 13.7 ms per 30 s chunk on B200 (46.7 to 13.0 ms on B300),
the decode step from 6.20 to 4.59 ms (6.05 to 4.54 ms) and a request (one clip,
a 217-row prompt, 64 tokens) from 516 to 342 ms (499 to 332 ms); the decoder
plan shrinks from 20.1 to 13.3 GiB. On 80 LibriSpeech test-clean clips the word
error rate is 8.7% (FP32 GEMMs: 8.9%, Transformers BF16: 8.3%).
