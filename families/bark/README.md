# Bark

This family builds Suno Bark (`suno/bark-small` and `suno/bark`) for
`text_to_audio`. One bundle holds four TensorRT engines: the semantic, coarse and
fine GPT-style stages (12 layers, hidden size 768 for bark-small) and the EnCodec
decoder. The C++ runtime runs the semantic and coarse stages token by token with
a KV cache, then the fine stage in one pass and the codec; it does not use CUDA
graphs. The manifests build bark-small in fp16 and fp32 and bark large in fp32,
with tensor parallel size 1 and 4. FP8 (`quantization=fp8`) builds on the fp16
engines; see below.

## FP8 quantization

`--precision fp16 --quantization fp8` quantizes the transformer projections of the
original checkpoint at build time. The default build is unchanged (fp16, no
quantization). FP8 with fp32, with tensor parallelism and with an already quantized
checkpoint (`hf_quant_config.json` or `quantization_config`) is refused, and so is a
model config without calibrated scales (only bark-small has scales).

```sh
trtmc build suno/bark-small -o bark-small-fp8.bundle \
    --revision 1dbd7a128513b8ae4a4e2130fed57b7ac9da5bcd \
    --task text_to_audio --precision fp16 --quantization fp8 --max-sequence-length 1024
```

### Recipe

No FP8 or NVFP4 checkpoint of Bark exists on the Hub, and no official quantization
config exists for it. Each quantized projection is built as
`input -> Quantize -> Dequantize(fp32) -> MatMul`, with the weight
`FP8 constant -> Dequantize(fp32)`, and the result is cast back to fp16.

| Choice | Decision |
|---|---|
| Quantized (108 projections) | `w_q`, `w_k`, `w_v`, `w_fc1`, `w_fc2` of every layer of the semantic, coarse and fine stages (12 layers each in bark-small) |
| fp16 | attention output projections `w_o` (TensorRT 11.4 cannot compile an FP8 Quantize right after the fused attention), embeddings, layer norms, LM heads, the attention and the KV cache, the EnCodec decoder |
| Weight scale | per tensor, amax / 448 of the weight, at build time (FP8 weights are not stored) |
| Activation scale | static, per tensor: max(abs(input)) / 448, recorded with forward pre-hooks while the Transformers fp32 model synthesizes 48 LibriSpeech validation transcripts (`openslr/librispeech_asr` revision `71cacbfb7e2354c4226d01e70d77d5fca3d04ba1`, all three stages); `w_q`, `w_k` and `w_v` share one scale; stored in `fp8_activation_scales.json`, keyed by the model config (hidden size and layers of each stage) |
| Outlier rule | a projection whose input scale is above 20x the median scale stays fp16; none in the bark-small table (largest 19.2x) |
| Dequantize type | fp32: with fp16 Dequantize outputs the FP8 GEMM can overflow fp16 once an output exceeds about 65504 x input scale x weight scale |
| Build option | TensorRT's fused dual-GEMM pattern is turned off when the TensorRT build lists it (it fails to compile with scalar-scale FP8) |

### Results

`suno/bark-small` at the manifest revision, TensorRT 11.4.0.106, B200 / B300.

Speed. The C++ runtime has no CUDA graphs, so the eager numbers are what it runs.
Engine parts from Python on real-size inputs, median of 9 interleaved rounds of 200
calls, ms (CUDA graph / eager enqueue):

| Part | fp32 | fp16 (default) | FP8 | FP8 vs fp16, eager |
|---|---|---|---|---|
| semantic decode step | 0.744 / 0.949, 0.720 / 0.909 | 0.545 / 0.675, 0.532 / 0.658 | 0.556 / 0.589, 0.545 / 0.578 | 1.15x / 1.14x |
| coarse decode step | 0.745 / 0.951, 0.727 / 0.916 | 0.547 / 0.679, 0.534 / 0.660 | 0.552 / 0.581, 0.540 / 0.572 | 1.17x / 1.15x |
| semantic prefill (257) | 1.906 / 2.379, 1.844 / 2.276 | 1.588 / 1.996, 1.490 / 1.879 | 1.515 / 1.688, 1.432 / 1.611 | 1.18x / 1.17x |
| fine pass (1024) | 1.358 / 1.404, 1.294 / 1.327 | 1.111 / 1.164, 1.040 / 1.079 | 1.110 / 1.163, 1.041 / 1.076 | 1.00x / 1.00x |

With CUDA graphs FP8 is 0.98x to 1.05x of fp16: the eager gain comes from fewer
kernel launches per step, not from faster math.

End to end with the native runtime (`trtmc generate-audio`, 100 sentences, same
seed per sentence; CLI wall time including the bundle load, divided by the audio
length, median): fp32 690 / 649, fp16 523 / 536, FP8 510 / 500 ms per second of
audio, FP8 1.03x / 1.07x of fp16. Bundle: fp32 1553 MiB, fp16 1007 MiB, FP8 786 MiB
(-22% against fp16).

Quality against the original fp32 model, native runtime, 100 LibriSpeech
`clean/test` transcripts (40 to 160 characters; calibration used the validation
split), transcribed with `openai/whisper-large-v3-turbo`. B200 / B300:

| Bundle | WER vs text | sentences with WER above 0.5 | non-finite audio samples |
|---|---|---|---|
| fp32 | 7.95% / 8.30% | 0 / 0 | 0 |
| fp16 (default) | 7.49% / 7.38% | 0 / 1 | 0 |
| FP8 | 9.86% / 29.45% | 4 / 2 | 0 |

FP8 is a real quality loss: on most sentences it speaks as well as fp16, but 2 to
4 of 100 sentences become unintelligible (fp16: 0 to 1), and one of them makes
Whisper produce a long wrong transcript, which dominates the B300 WER. The audio
moves further from the fp32 audio than fp16 does. No non-finite value in the audio
or in the engine logits (semantic prefill logits against Transformers fp32: cosine
0.9965, same top-1). TensorRT 11.1 builds the FP8 bundle without a non-finite
logit.

### Test

The premerge case `bark-small-fp8` runs the FP8 bundle through the native runtime
with the existing audio check of this family (Whisper transcript within a
normalized edit distance of 0.15 of the prompt): 0.00 on B200 and B300. Builds with
the activation scales multiplied by 0.1 (0.87 to 0.96) and 0.3 (0.74 to 0.94) fail
it.
Scales x3 give 0.04 (B200) and 0.17 (B300); larger scales only lose resolution
near zero in e4m3, so they are not a broken build.

### NVFP4

W4A4 NVFP4 (block-16 weights at build time, dynamic block-16 activations with
the same calibrated global scales) on the same 108 projections: the bundle is 32%
smaller, the decode step is 1.15x to 1.16x faster on B200 but only 1.02x on B300
(TensorRT 11.4), and the dynamic quantize kernels make the eager step slower than
FP8. The semantic prefill logits contain NaN on both GPUs and the decode step
logits drift (cosine 0.959 to the fp16 engine), so NVFP4 is not usable as is.
