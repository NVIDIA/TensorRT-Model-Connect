# SEW-D Tiny

SEW-D Tiny provides single-utterance English speech transcription from 16 kHz
PCM with greedy CTC decoding. The TensorRT backend builds in fp16 by default
(`--precision fp32` keeps the FP32 engine).
The engine uses the actual utterance length and accepts 4,000 to 960,000 frames
by default. The builder's maximum sequence length is measured in PCM frames.

The qualified checkpoint is
[optimum-intel-internal-testing/sew-d-tiny-100k-ft-ls100h](https://huggingface.co/optimum-intel-internal-testing/sew-d-tiny-100k-ft-ls100h).
The builder reads its original safetensors weights. The E2E case uses
Transformers SEW-D as the reference. The fp32 case compares the decoded text and
CTC IDs for the same waveform exactly; the fp16 case bounds the word error rate
against the Transformers transcript and the mean per-frame KL of the engine's CTC
distributions against the Transformers logits (`max_word_error_rate`, `max_frame_kl`). See the repository's [asset licenses](../../ASSET_LICENSES.md)
for the audio fixture.

## Precision

fp16 is the default. The convolutions, projections, attention and CTC head run in
fp16; every normalization (the first feature-encoder group norm, the feature,
relative-embedding and encoder layer norms) takes its statistics and affine term in
fp32. The engine still reads fp32 audio and writes fp32 logits, so the runtime and the
bundle format are unchanged. `--precision fp32` builds the previous FP32 engine (TF32
off).

TensorRT 11.5, one utterance, request time (upload of the waveform, engine, download of
the logits, greedy CTC), median of 7 interleaved rounds of 20 requests; B200 / B300:

| Clip | fp32 (ms) | fp16 (ms) | Speedup |
|---|---|---|---|
| 2 s | 2.03 / 1.96 | 1.00 / 1.38 | 2.03x / 1.42x |
| 5 s | 2.09 / 2.01 | 0.95 / 1.35 | 2.19x / 1.49x |
| 15 s | 2.94 / 2.95 | 1.61 / 1.81 | 1.83x / 1.63x |
| 30 s | 5.04 / 5.16 | 3.04 / 3.29 | 1.66x / 1.57x |
| 60 s | 10.71 / 10.76 | 7.47 / 7.49 | 1.43x / 1.44x |

The plan shrinks from 126 to 74 MiB (B200) / 75 MiB (B300). Long clips are bound by the
disentangled attention (score gathers and softmax over all frames), not by the projections.

Quality against the Transformers fp32 model on 399 LibriSpeech test clips (200 clean,
199 other, at most 29.5 s, 8542 words) and six joined clips of 46 to 59 s (892 words),
B200 / B300:

| Engine | WER vs reference text, clips / joined | transcripts equal to Transformers | mean frame KL | non-finite |
|---|---|---|---|---|
| Transformers fp32 | 13.70% / 12.56% | - | - | - |
| fp32 | 13.70% / 12.56% | 399 / 399 | 0.00000 | 0 |
| fp16 | 13.72% / 13.72%, 12.67% / 12.56% | 387 / 389 | 0.00027 / 0.00048 | 0 |

On the E2E clip the fp16 engine gives the exact transcript with a frame KL of
0.000005 / 0.00003; the fp16 premerge case (`sew-d-tiny-100k-ft-ls100h-fp16`)
allows a word error rate of 0.05 and a frame KL of 0.002.

## FP8 quantization

`--quantization fp8` builds FP8 self-quantization of the encoder projections on the
fp16 graph (FP8 with `--precision fp32` is refused). The default stays unquantized. No
FP8 or NVFP4 SEW-D checkpoint exists and no official quantization config exists, so the
original checkpoint is quantized at build time; a checkpoint that is already quantized
(`hf_quant_config.json` or `quantization_config`) is refused.

```sh
trtmc build optimum-intel-internal-testing/sew-d-tiny-100k-ft-ls100h \
    --revision 65384f55f667b8af9669f2e2e661b34103b62a05 \
    --task speech_transcription --quantization fp8 -o sew-d-fp8.bundle
```

### Recipe

The recipe follows the audio guidelines (ModelOpt and EdgeLLM public recipes) and the
wav2vec2 family, which has the same encoder design.

| Choice | Decision |
|---|---|
| Quantized (72) | `query_proj`, `key_proj`, `value_proj`, `attention.output.dense`, `intermediate.dense`, `output.dense` of the 12 encoder layers |
| Not quantized | the feature-encoder convolutions, the feature projection, the positional convolution, the relative-position projections (a constant that folds at build time), the upsampling projection, the norms, the attention matmuls and softmax, the CTC head |
| Weight scale | per tensor, `max(abs(weight)) / 448`, computed at build time (FP8 weights are not stored) |
| Activation scale | static, per tensor: `max(abs(input)) / 448`, recorded with forward pre-hooks on the Transformers fp32 model over 192 LibriSpeech validation clips (96 clean, 96 other, `openslr/librispeech_asr` revision `71cacbfb7e2354c4226d01e70d77d5fca3d04ba1`) and four joined clips of about 60 s, so the scales cover the longest input; q, k and v share one scale (one input); stored in `fp8_activation_scales.json` (largest scale 1.9x the median) |
| Scale key | model config and the first three CTC head biases; another checkpoint needs its own entry (`calibrate_fp8_scales.py`) |
| Graph | `input -> Quantize -> Dequantize(fp16) -> MatMul <- Dequantize(fp16) <- FP8 weight`; TensorRT's dual-GEMM build route is turned off when the TensorRT build lists it |

The plan runs the 72 projections as FP8 GEMMs (inspector: 144 FP8 layers). Leaving out
one projection type (q/k/v, o, fc1 or fc2) lowers the mean frame KL only from 0.032 to
0.023 to 0.029 and grows the plan by 1 to 8 MiB, so every projection is quantized.

### Results

TensorRT 11.5, same request measurement as in "Precision"; B200 / B300:

| Clip | fp16 (ms) | FP8 (ms) | FP8 vs fp16 | FP8 vs fp32 |
|---|---|---|---|---|
| 2 s | 1.00 / 1.38 | 1.00 / 1.43 | 1.00x / 0.96x | 2.04x / 1.36x |
| 5 s | 0.95 / 1.35 | 0.97 / 1.40 | 0.99x / 0.97x | 2.16x / 1.44x |
| 15 s | 1.61 / 1.81 | 1.58 / 1.62 | 1.02x / 1.12x | 1.86x / 1.82x |
| 30 s | 3.04 / 3.29 | 2.99 / 3.19 | 1.01x / 1.03x | 1.68x / 1.62x |
| 60 s | 7.47 / 7.49 | 7.39 / 7.34 | 1.01x / 1.02x | 1.45x / 1.47x |
| Plan (MiB) | 73.5 / 75.0 | 54.4 / 54.9 | -26% / -27% | -57% / -56% |

The projections are a small share of the request (width 384); the gain is the plan size.

Quality against the Transformers fp32 model, same clips as in "Precision", disjoint from
the calibration clips; B200 / B300:

| Engine | WER vs reference text, clips / joined | WER vs Transformers transcript | transcripts equal to Transformers | mean frame KL | frame argmax agreement | non-finite |
|---|---|---|---|---|---|---|
| Transformers fp32 | 13.70% / 12.56% | - | - | - | - | - |
| fp16 | 13.72% / 13.72%, 12.67% / 12.56% | 0.19% / 0.12% | 387 / 389 | 0.00027 / 0.00048 | 0.9992 / 0.9992 | 0 |
| FP8 | 13.66% / 13.69%, 12.67% / 12.67% | 2.87% / 2.99% | 245 / 235 | 0.031 / 0.034 | 0.9838 / 0.9840 | 0 |

FP8 keeps the WER against the reference text, but it is not the same model output:
about 3% of the words of the Transformers transcript change and about 40% of the
transcripts differ in at least one character (fp16: 3%). No non-finite logit on the
clips or on stress inputs (silence, white noise, clipped loud speech, a square wave,
60 s of tiled speech).

### Test

The premerge case `sew-d-tiny-100k-ft-ls100h-fp8` cannot use the exact transcript
check: FP8 changes one of the 64 words of the E2E waveform on some builds. It bounds
the word error rate against the Transformers transcript (0.1) and the mean per-frame KL
of the bundle's engine logits against the Transformers logits (0.05), because an
under-scaled build can keep the transcript within one word. Measured with the E2E test
(native runtime, then the engine from the bundle in Python), TensorRT 11.5:

| Build | Word error rate (B200 / B300) | Frame KL (B200 / B300) | Result |
|---|---|---|---|
| FP8 | 0.016 / 0.000 | 0.0100 / 0.0147 | pass |
| FP8, activation scales x0.1 | 1.000 / 1.000 (`AAAAAASAAAAAAA`) | 1.542 / 1.541 | fail |
| FP8, activation scales x0.3 | 0.016 / 0.016 | 0.135 / 0.133 | fail (KL) |
| FP8, activation scales x3 | 0.016 / 0.000 | 0.023 / 0.0073 | pass (larger scales only lose resolution near zero in e4m3) |
