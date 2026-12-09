# Data2Vec Audio Base CTC

This family builds [facebook/data2vec-audio-base-960h](https://huggingface.co/facebook/data2vec-audio-base-960h)
(revision `32331f3123e703528918aa688a9a38232d58c872`) for the
`speech_transcription` Task on one TensorRT GPU. It takes 16 kHz PCM,
averages interleaved channels to mono, and returns the greedy CTC transcript
and collapsed token IDs. The default engine profile accepts 400 to 480,000
samples. `--max-sequence-length` sets the upper bound in samples.

```bash
trtmc build facebook/data2vec-audio-base-960h -o data2vec.bundle --precision fp32 \
  --revision 32331f3123e703528918aa688a9a38232d58c872
trtmc transcribe data2vec.bundle --input speech.wav
```

The FP32 engine takes the original waveform length. It applies channel
normalization to each convolutional frame, encodes the five grouped
positional convolutions, and computes CTC logits without padding or a KV
cache. Use the existing C/C++ Speech Transcription Task for SDK calls.

The premerge cases compare the CLI and C++ SDK transcripts and token IDs
against Transformers on the original LibriSpeech WAV and at both profile
bounds. Boundary WAVs are generated from the same utterance. See
[ASSET_LICENSES.md](../../ASSET_LICENSES.md) for fixture provenance.
