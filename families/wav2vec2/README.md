# Wav2Vec2 CTC layouts

The family builds fp32 (default) or fp16 CTC graphs for group-normalized and per-frame
layer-normalized feature encoders, with or without convolution bias. Encoder
blocks retain the checkpoint's post-norm or stable pre-norm order. Stable
checkpoints apply the encoder-level normalization after the blocks.

## Precision

fp32 is the default. `precision=fp16` builds the convolutions, projections,
attention and CTC head in fp16 and keeps every normalization (feature-encoder
group or layer norm, feature-projection and encoder layer norms) in fp32; the
engine still reads fp32 audio and writes fp32 logits, so the runtime and bundle
format are unchanged. The fp32 network definition is unchanged.
`quantization=fp8` adds FP8 encoder projections to the fp16 graph (see
"FP8 quantization" below).

Measured on TensorRT 11.4, batch 1, GPU time of one clip (ms), median of 7
interleaved rounds; B200 / B300:

| Checkpoint | Clip | fp32 | fp16 | Speedup |
|---|---|---|---|---|
| wav2vec2-base-960h | 2 s | 5.17 / 4.97 | 1.06 / 1.09 | 4.9x / 4.6x |
| wav2vec2-base-960h | 5 s | 5.61 / 5.36 | 1.17 / 1.19 | 4.8x / 4.5x |
| wav2vec2-base-960h | 30 s | 20.86 / 20.42 | 3.04 / 3.06 | 6.9x / 6.7x |
| wav2vec2-large-xlsr-53-japanese | 5 s | 6.68 / 6.42 | 1.08 / 1.18 | 6.2x / 5.4x |
| wav2vec2-large-xlsr-53-japanese | 30 s | 47.90 / 46.14 | 3.39 / 4.00 | 14.1x / 11.5x |

The plan is half the size (base 363 to 184 MiB, XLSR 1216 to 612 MiB).

Quality against the Transformers fp32 model (B200 / B300):

- wav2vec2-base-960h, 400 LibriSpeech test clips (200 clean, 200 other,
  46 min): WER against the reference text 5.70% / 5.72% for fp16, 5.68% for
  fp32 and for the Transformers model; 393 / 394 of 400 fp16 transcripts are
  identical to the Transformers transcript (fp32: 399), logit cosine at least
  0.9997.
- wav2vec2-large-xlsr-53-japanese, 200 JSUT clips (13 min): CER against the
  reference text 12.52% for fp16, fp32 and the Transformers model; 199 / 200 of
  200 fp16 transcripts identical to the Transformers transcript (fp32: 200),
  logit cosine at least 0.9996.
- No non-finite logit.

fp16 therefore does not promise the exact reference transcript that fp32 gives.
On the base checkpoint the E2E waveform has a frame whose two best tokens are
0.014 apart, and some fp16 builds change one character there, so the fp16
premerge case (`wav2vec2-xlsr-53-japanese-fp16`, exact transcript and CTC ids)
uses the XLSR checkpoint, whose closest frame on that waveform is 0.092 apart.

The existing `facebook/wav2vec2-base-960h` manifest remains unchanged. The new
`jonatasgrosman/wav2vec2-large-xlsr-53-japanese` manifest pins revision
`cf031e020336460d15a417eba710bbc5bb43be9a`: layer-normalized convolutions with bias,
24 stable encoder blocks, width 1024 and a 2341-token CTC head. The official
model card declares Apache-2.0.

The builder reads only single-file `model.safetensors`. For an older official
`pytorch_model.bin`, first run the explicit family conversion on CPU:

```sh
python -m families.wav2vec2.convert_checkpoint MODEL_DIR/pytorch_model.bin MODEL_DIR/model.safetensors
```

Conversion requires PyTorch 2.10.0 or newer, including the
[restricted-loading security fix](https://github.com/pytorch/pytorch/security/advisories/GHSA-63cw-57p8-fm3p).
It uses `weights_only=True`,
validates a nonempty tensor dictionary and refuses to overwrite its destination.
It preserves tensor names and dtypes. The direct E2E performs this preparation
in a temporary directory without modifying the cached official checkpoint.
Sharded checkpoints and adapters are not implemented.

The checkpoint's CTC vocabulary determines the output language. A
`source_language` hint does not replace that vocabulary or select a different
language head. Input is true-length PCM at the checkpoint's declared sample
rate; no resampling or padded-batch attention mask is introduced. Rebuild the
bundle and family runtime to obtain the extended behavior; the bundle schema
and Task API are unchanged.

CPU tests compare production family dataflow with Transformers' own randomly
initialized small feature encoders and encoder blocks. TensorRT graph operations
are replaced by CPU operations for these tests. Native tests exercise the real
CTC pipeline with a fake engine and Japanese vocabulary. They do not establish
TensorRT engine correctness, official-checkpoint parity, Japanese recognition
quality or performance.

The new direct E2E uses the existing non-silent English waveform fixture and
requires an exact transcript and CTC-token match to the official Japanese
checkpoint. It fails on an empty reference transcript. This is an inference
parity workload, not a Japanese WER/CER evaluation; it has not been run locally.

## FP8 quantization

`quantization=fp8` builds FP8 self-quantization of the encoder projections on the
fp16 graph (`precision=fp16`; FP8 with the fp32 graph is refused). The default build
is unchanged (fp32, no quantization). No FP8 or NVFP4 wav2vec2 checkpoint exists on
the Hub and no official quantization config exists for it, so the original
checkpoint is quantized at build time; a checkpoint that is already quantized
(`hf_quant_config.json` or `quantization_config`) is refused.

```sh
trtmc build facebook/wav2vec2-base-960h -o wav2vec2-base-960h-fp8.bundle \
    --revision 22aad52d435eb6dbaf354bdad9b0da84ce7d6156 \
    --task speech_transcription --precision fp16 --quantization fp8
```

### Recipe

| Choice | Decision |
|---|---|
| Quantized (72) | `q_proj`, `k_proj`, `v_proj`, `out_proj`, `intermediate_dense`, `output_dense` of the 12 encoder layers |
| Not quantized | the 7 feature-encoder convolutions, the feature projection, the positional convolution, every norm (fp32), the attention matmuls and softmax, the CTC head |
| Weight scale | per tensor, amax / 448 of the checkpoint weight, at build time (FP8 weights are not stored) |
| Activation scale | static, per tensor: max(abs(input)) / 448, recorded with forward pre-hooks on the Transformers fp32 model over 192 LibriSpeech validation clips (96 `clean`, 96 `other`, the first rows of `openslr/librispeech_asr` revision `71cacbfb7e2354c4226d01e70d77d5fca3d04ba1`); stored in `fp8_activation_scales.json` |
| Scale key | model config (width, layers, vocabulary) and the first three CTC head biases; another checkpoint needs its own entry (`calibrate_fp8_scales.py`) |
| Outlier rule | a projection whose input scale is above 20x the median scale stays fp16; none in the committed table (largest 12.5x) |
| Graph | `input -> Quantize -> Dequantize(fp16) -> MatMul <- Dequantize(fp16) <- FP8 weight`; TensorRT's dual-GEMM build route is turned off when the TensorRT build lists it |

The Dequantize layers output fp16. An fp32 Dequantize in this fp16 graph gives a
wrong engine on TensorRT 11.4 (WER near 100%, no FP8 GEMM in the plan; correct on
11.1), so it is not used.

### Results

`facebook/wav2vec2-base-960h` at revision
`22aad52d435eb6dbaf354bdad9b0da84ce7d6156`, TensorRT 11.4, batch 1, GPU time of
one clip with CUDA graph replay, median of 7 interleaved rounds; B200 / B300.

| Item | fp32 (default) | fp16 graph | FP8 | FP8 vs fp32 | FP8 vs fp16 |
|---|---|---|---|---|---|
| 2 s clip (ms) | 5.161 / 4.984 | 1.057 / 1.100 | 1.044 / 1.013 | 4.94x / 4.92x | 1.01x / 1.09x |
| 5 s clip (ms) | 5.605 / 5.364 | 1.162 / 1.190 | 1.145 / 1.102 | 4.90x / 4.87x | 1.02x / 1.08x |
| 15 s clip (ms) | 10.230 / 9.819 | 1.963 / 1.943 | 1.924 / 1.846 | 5.32x / 5.32x | 1.02x / 1.05x |
| 30 s clip (ms) | 20.871 / 20.091 | 3.067 / 3.052 | 2.977 / 2.863 | 7.01x / 7.02x | 1.03x / 1.07x |
| Plan size (MiB) | 362.5 | 183.6 / 185.1 | 103.4 | -71% | -44% |

Quality against the original fp32 model (Transformers), 400 LibriSpeech test clips
(200 `clean`, 200 `other`, 46 min, at most 29 s each), disjoint from the
calibration clips; B200 / B300:

| Engine | WER vs reference text | WER / CER vs Transformers transcript | transcripts identical to Transformers | logit cosine mean / min | frame argmax agreement | non-finite logits |
|---|---|---|---|---|---|---|
| Transformers fp32 | 5.68% | - | - | - | - | - |
| fp32 (default) | 5.68% | 0.01% / 0.00% | 399 | 1.00000 / 0.99996 | 0.9997 | 0 |
| fp16 graph | 5.69% | 0.13% / 0.02% | 391 | 0.99995 / 0.99980 | 0.9982 | 0 |
| FP8 | 5.58% / 5.66% | 0.99% / 0.19%, 0.85% / 0.18% | 348 / 350 | 0.99731 / 0.99311 | 0.9778 / 0.9773 | 0 |

FP8 keeps the WER against the reference text (5.58% to 5.66% against 5.68%), but it
is not the same model output: about 1% of the words of the Transformers transcript
change and 12% to 13% of the transcripts differ in at least one character (fp16:
2%). No non-finite logit on the 400 clips or on the stress inputs (silence, white
noise, clipped loud speech, 30 s tiled speech, a square wave, impulses, the
shortest clip). TensorRT 11.1 (B200) builds the FP8 engine; no non-finite logit on
the stress inputs, and the unit tests pass on 11.1 and 11.4.

### Test

The premerge case `wav2vec2-base-960h-fp8` cannot use the exact transcript check
of the fp32 case: FP8 changes 2 to 4 of the 207 frames of the test waveform and one
word of its 8. It checks the word error rate against the Transformers transcript
instead (`max_word_error_rate` 0.25, at most 2 of 8 words). Measured on B200 and
B300, TensorRT 11.4:

| Build | Word error rate | Result |
|---|---|---|
| FP8 | 0.125 | pass |
| FP8, activation scales x0.1 | 1.000 (empty transcript) | fail |
| FP8, activation scales x0.3 | 0.500 / 0.375 | fail |
| FP8, activation scales x3 | 0.125 / 0.000 | pass (larger scales only lose resolution near zero in e4m3) |

The bound passes up to 2 of the 8 words. The margin is small: the FP8 engine of
TensorRT 11.1 (B200) changes 2 words of this waveform ("HALO", "WEAZAR"), so it is at
the limit, and the x0.3 build changes 3 (B300) or 4 (B200).
