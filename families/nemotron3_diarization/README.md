# Nemotron 3 Diarization

This family builds `nvidia/Nemotron-3-Diarization` for `audio_to_timed_labels`
as two fp32 TensorRT engines: `embedder.plan` projects stacked mel frames to
the encoder width, and `encoder.plan` runs one step of the offline chunk loop
(speaker cache, FIFO queue and one chunk with look-ahead) through the 31-layer
RoPE transformer (width 512) and the speaker head, giving per-10 ms logits for
up to 8 speakers. The family has no quantized build.

## Quantization

FP8 and NVFP4 are not used, and no quantized engine was built or measured on
GPU for this family. The model is small: about 99.2M parameters (about 397 MB
in fp32), of which about 97.5M are in the linear layers of the 31 encoder
layers (width 512, feed-forward 2048). The weights read in about 0.05 ms at
about 8 TB/s, so at batch 1 the steps are not bound by weight reads, and the
512-wide GEMMs are too small for a useful FP8 or NVFP4 gain. The family also
builds fp32 only: the speaker cache keeps the frames that the head ranks
highest, so a precision that changes that ranking changes which frames later
chunks attend to, not only the logits of one chunk. The E2E test allows a
logit error of 1e-3.
