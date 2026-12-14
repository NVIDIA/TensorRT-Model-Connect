# SEW-D Tiny

SEW-D Tiny provides single-utterance English speech transcription from 16 kHz
PCM with greedy CTC decoding. The TensorRT backend builds and runs in FP32.
The engine uses the actual utterance length and accepts 4,000 to 960,000 frames
by default. The builder's maximum sequence length is measured in PCM frames.

The qualified checkpoint is
[optimum-intel-internal-testing/sew-d-tiny-100k-ft-ls100h](https://huggingface.co/optimum-intel-internal-testing/sew-d-tiny-100k-ft-ls100h).
The builder reads its original safetensors weights. The E2E case uses
Transformers SEW-D as the reference and compares the decoded text and CTC IDs
for the same waveform. See the repository's [asset licenses](../../ASSET_LICENSES.md)
for the audio fixture.
