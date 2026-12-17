# Voxtral Realtime

`mistralai/Voxtral-Mini-4B-Realtime-2602` supports the `speech_transcription` task for complete 16 kHz PCM recordings. The runtime averages interleaved channels and the model selects the language automatically. The default BF16 TensorRT bundle fits recordings up to 26.08 seconds. A shorter `max_sequence_length` reduces the recording capacity by 80 ms per decoder row.

The audio engine applies the causal convolutional frontend, sliding-window attention, and projector. The decoder adds each projected audio row to the preceding token embedding and applies the checkpoint's delay conditioning. The runtime keeps keys and values for the duration of the recording and resets them on the next request.

The pinned E2E case rebuilds the bundle and transcribes a complete LibriSpeech recording. It compares the public task response with Transformers and the corpus transcript.
