# Mirage

This family builds the `Cactus-Compute/mirage` vision-language checkpoint
(`mirage.cact` weight archive) for `images_text_to_text` as three FP32 TensorRT
engines: an image encoder on a 512x512 canvas, a cross-attention key/value
projector, and a token decoder.

## Quantization

FP8 and NVFP4 are not used and were not measured. The checkpoint is a small
mobile model (about 0.2 GB on disk) in the Cactus `.cact`
format, which stores tensors as FP16, FP32 or 2- to 4-bit codebook groups;
the builder expands them to FP32. Quantizing codebook weights again to FP8 or
NVFP4 would add a second rounding on top of the codebook, and the
matrix multiplies are too small for a batch-1 engine to gain from FP8 or NVFP4
GEMMs: the encoder and the key/value projector run once per image, and each
decode step is bound by kernel launches.
