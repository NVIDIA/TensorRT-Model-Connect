# UniSpeech-SAT speaker embedding

The TensorRT bundle (fp16 by default) for `microsoft/unispeech-sat-base-plus-sv` exposes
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

## Precision

The default build is fp16; `--precision fp32` builds the previous float32 engine
(TF32 off). In fp16 the convolutions, projections and attention of the speech
encoder run in fp16; every norm takes its statistics and affine term in float32,
and the weighted layer sum, the TDNN layers, the statistics pooling and the
x-vector projection stay in float32. The engine still reads the float32 waveform
and writes the float32 embedding, so the runtime and the bundle format do not
change.

TensorRT 11.5, request time (waveform upload, engine, embedding download), median
of 7 rounds of 20 requests on LibriSpeech speech, B200 / B300:

| Utterance | fp32 | fp16 (default) | Speedup |
|---|---|---|---|
| 1 s | 5.49 / 5.37 ms | 1.35 / 1.33 ms | 4.1x / 4.0x |
| 3 s | 5.75 / 5.63 ms | 1.46 / 1.47 ms | 3.9x / 3.8x |
| 5 s | 6.35 / 6.11 ms | 1.59 / 1.59 ms | 4.0x / 3.8x |
| 10 s | 8.24 / 8.02 ms | 2.11 / 2.10 ms | 3.9x / 3.8x |

The plan is 385 MiB in fp32 and 205 / 207 MiB in fp16.

Quality against the Transformers fp32 model on 400 LibriSpeech test utterances
(every k-th row of `clean` and `other` `test`, 72 speakers, cut to at most 10 s),
B200 / B300:

| Engine | Speaker EER (all pairs) | Mean / smallest embedding cosine | Mean / largest pair-score error |
|---|---|---|---|
| Transformers fp32 | 8.57% | - | - |
| fp32 | 8.57% | 1.0 / 1.0 | 0 / 1e-6 |
| fp16 | 8.59% | 0.999999 / 0.999995 | 0.0002 / 0.0019 |

The pair-score error is the change of the cosine score of a pair of utterances.
No fp16 embedding is non-finite on the test utterances or on silence, white noise,
clipped loud speech, a square wave and the shortest accepted input.

The fp16 premerge case runs the two clips of the fp32 case and bounds each value
at 0.05 absolute plus 5% relative error, the embedding cosine at 0.9999 and the
pair-score error at 0.005 (measured: cosine 0.999999, pair-score error 0.0003 to
0.0005).
9:    python -m families.unispeech_sat.calibrate_fp8_scales fetch --out clips
10:    python -m families.unispeech_sat.calibrate_fp8_scales calibrate --model-dir <checkpoint> --clips clips
12:``fetch`` writes LibriSpeech validation clips (clean and other) of at most 30 s as
57:def fetch_clips(out: Path, per_split: int) -> None:
58:    """Write the first ``per_split`` clips of each split that last at most 30 s."""
74:    print(f"wrote {len(list(out.glob('*.wav')))} clips to {out}")
77:def calibrate(model_dir: Path, clips: Path) -> None:
78:    """Record the input range of every quantized projection over the clips; store the scales."""
83:    from .model import MAX_SAMPLES, MIN_SAMPLES
91:    files = sorted(clips.glob("*.wav"))
93:        raise RuntimeError(f"no wav clips in {clips}")
112:            if len(samples) < MIN_SAMPLES:
132:    fetch.add_argument("--per-split", type=int, default=96)
135:    run.add_argument("--clips", type=Path, required=True)
138:        fetch_clips(args.out, args.per_split)
140:        calibrate(args.model_dir, args.clips)

## FP8 quantization

`--quantization fp8` builds FP8 self-quantization of the encoder projections on
the fp16 graph (`--precision fp16`, the default; FP8 with the fp32 graph is
refused). The default build stays unquantized. No FP8 or NVFP4 checkpoint and no
official quantization config exist for this model, so the recipe is the public
ModelOpt / TensorRT one for speech encoders: every linear of every encoder layer,
per-tensor scales.

- Quantized (72 projections): `q_proj`, `k_proj`, `v_proj`, `out_proj`,
  `intermediate_dense` and `output_dense` of all 12 layers. The exported graph
  (ONNX opset 19 for this build) gets `QuantizeLinear -> DequantizeLinear(fp16)`
  on the input of each projection and an FP8 weight followed by
  `DequantizeLinear(fp16)`.
- Unquantized: the feature-encoder and positional convolutions, the feature
  projection, the norms, the weighted layer sum and the x-vector head.
- Weights are quantized while the graph is built (one scale per tensor,
  `max(abs(weight)) / 448`); FP8 weights exist only in the temporary graph and the
  engine, they are never stored.
- Activation scales are static, one per projection, in
  `fp8_activation_scales.json`. `calibrate_fp8_scales.py` (developer tool, not
  used by the build) records `max(abs(input)) / 448` over the first 10 s of 192
  LibriSpeech validation clips (96 `clean`, 96 `other`) through the Transformers
  fp32 model. No scale is above 3.8x the median of its kind. A checkpoint
  without an entry is refused and the error names the tool; an already quantized
  checkpoint is refused.

TensorRT 11.5, same measurement as in "Precision"; request time, B200 / B300:

| Utterance | fp16 (default) | fp16 + FP8 | FP8 vs fp16 |
|---|---|---|---|
| 1 s | 1.35 / 1.33 ms | 1.33 / 1.28 ms | 1.01x / 1.04x |
| 3 s | 1.46 / 1.47 ms | 1.44 / 1.39 ms | 1.02x / 1.05x |
| 5 s | 1.59 / 1.59 ms | 1.57 / 1.52 ms | 1.01x / 1.05x |
| 10 s | 2.11 / 2.10 ms | 2.09 / 2.02 ms | 1.01x / 1.04x |

The plan is 39% smaller (205 / 207 to 126 MiB). The plan inspector shows FP8 GEMM
kernels (FP8 activation and FP8 weight) for the quantized projections: four per
layer, since q, k and v share one GEMM. The engine is bound by kernel launches and
the x-vector head at these lengths, so FP8 is about as fast as fp16 and the gain
is the plan size.

Quality against the Transformers fp32 model on the 400 test utterances of
"Precision" (B200 / B300):

| Engine | Speaker EER (all pairs) | Mean / smallest embedding cosine | Mean / largest pair-score error |
|---|---|---|---|
| fp16 | 8.59% | 0.999999 / 0.999995 | 0.0002 / 0.0019 |
| fp16 + FP8 | 8.68% / 8.59% | 0.99985 / 0.9988 | 0.0033 / 0.026 |
| FP8, activation scales x0.3 | 9.56% | 0.984 / 0.92 | 0.033 / 0.26 |
| FP8, activation scales x0.1 | 15.9% | 0.891 / 0.57 | 0.093 / 0.51 |

No FP8 embedding is non-finite on the test utterances or on the stress inputs
listed in "Precision".

The FP8 premerge case runs the two clips of the fp32 case and bounds each value
at 0.15 absolute plus 10% relative error, the embedding cosine at 0.995 and the
pair-score error at 0.03 (measured: smallest cosine 0.9996 to 0.9997, pair-score
error 0.0009 to 0.0075 on B200 and B300). Builds with every activation scale
multiplied by 0.3 (smallest cosine 0.979) or 0.1 (0.78) fail the case on both
GPUs.
