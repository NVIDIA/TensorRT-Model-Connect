# UniSpeech-SAT speaker embedding

The FP32 TensorRT bundle for `microsoft/unispeech-sat-base-plus-sv` exposes
the `audio_to_speaker_embedding` Task through the native SDK. It returns
the checkpoint's 512-element x-vector after TDNN statistics pooling and
projection.

The initial single-GPU profile accepts one mono 16 kHz PCM float32 utterance,
from 8,000 through 160,000 samples, with values in [-1, 1]. The checkpoint
uses the waveform's original scale. The result contains the raw embedding
with an empty embedding-space identifier because the local checkpoint has
no canonical space identifier. Applications can compare vectors they
know were produced by the same model and configuration.

The manifest pins the checkpoint revision and compares the native SDK
vectors and their pairwise cosine score with the upstream Transformers
x-vector reference on two recorded speech clips.
