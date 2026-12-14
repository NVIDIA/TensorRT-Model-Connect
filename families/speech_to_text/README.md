# Speech2Text small LibriSpeech ASR

This family supports [facebook/s2t-small-librispeech-asr](https://huggingface.co/facebook/s2t-small-librispeech-asr)
through the `speech_transcription` Task and the `transcribe` CLI. It accepts
one mono 16 kHz English audio clip from 25 ms to 30 seconds.

The FP32 TensorRT bundle contains a convolutional subsampler and transformer
encoder, plus a cached autoregressive decoder. The runtime extracts
utterance-normalized log-Mel features and applies the checkpoint's five-beam
search. No Python process is needed for inference. Only single-GPU, unquantized
TensorRT builds are supported.

The premerge case compares the CLI transcript and token IDs against the
pinned Transformers model and checks both SDK entry points. See
[ASSET_LICENSES.md](../../ASSET_LICENSES.md) for the LibriSpeech fixture.
