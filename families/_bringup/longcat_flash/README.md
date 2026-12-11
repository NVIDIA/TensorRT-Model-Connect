# LongCat2 NVFP4 bring-up

The first expert's packed weights, FP8 block scales, and calibration scales
come directly from the pinned checkpoint. The TensorRT comparison covers the
gate, up, and down projections with FP32 activations and with NVFP4 activation
quantization. The quantized graph exposes each dequantized activation for
comparison against independent FP4 rounding and FP8 scale decoding.

Full checkpoint generation requires expert routing, distributed weight
placement, attention state, and public Task integration.
