# X-Codec2 speech token decoding

The FP32 TensorRT family implements the `audio_codebook_tokens_to_audio`
Task for the original [HKUSTAudio/xcodec2](https://huggingface.co/HKUSTAudio/xcodec2)
Vocos checkpoint. It reads the original safetensors decoder tensors,
projects the single finite scalar quantization codebook, runs the
convolutional and noncausal transformer decoder, and reconstructs the
waveform with window-normalized overlap-add.

The input is one codebook with integer IDs from 0 through 65535. Build with
`max_sequence_length` set to the desired number of codec frames, from 1
to 256. That bundle consumes exactly that count and returns 320 mono
float32 samples per frame at 16 kHz. The default is 256 frames. The
qualified path accepts codec tokens from a caller-provided encoder.

The pinned E2E uses the upstream speech fixture and the authors'
[Transformers conversion](https://huggingface.co/HKUSTAudio/xcodec2-hf) to
encode two input gains and compare native PCM. The qualification checks
peak error, SNR, shape, sample rate, and rejection of invalid codes and
profiles. The checkpoint is distributed under CC BY-NC 4.0.
