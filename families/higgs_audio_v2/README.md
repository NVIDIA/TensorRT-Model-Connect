# Higgs TTS 2

This family owns `bosonai/higgs-tts-2-3b-base` at revision
`d80c511612b3040ff2877ce3d408747df1739f11`, with
`bosonai/higgs-audio-v2-tokenizer` at
`815a03f1b57dcb5ae918db415f22cd0c8a6f0f54` in the checkpoint's
`audio_tokenizer/` directory. The decoder builds in fp16 by default; the acoustic
decoder always uses FP32 TensorRT execution (see "Precision").

The `audio_generation` Task accepts a plain UTF-8 utterance. The family applies
the published one-turn chat template with the system instruction
"Generate audio following instruction." Its native byte-level BPE retains the
published regex, whole-piece vocabulary shortcut, special tokens and Unicode
whitespace trimming. Control tokens in speech text are rejected.

The bundle owns a causal dual-FFN decoder and a waveform decoder. Text and audio
positions retain separate normalization and feed-forward parameters, shared
attention and the published scaled rotary embeddings. Audio embeddings sum eight
codebooks. The native generation loop retains the published BOS/EOS delay masks,
greedy code selection, delay reversal and clipping before residual codebook
reconstruction and the acoustic decoder. Odd-stride transposed convolutions
retain the codec's output padding; its final waveform has no added tanh.

The fixed capacity is 512 tokens for chat framing, text and generated audio.
Requests support 17–128 new decoder steps, producing mono float32 audio at
24,000 Hz with 960 samples per complete code frame. Generation recomputes the
causal prefix. This deterministic greedy profile disables repetition-aware
stochastic resampling (`ras_win_len=None`, `ras_win_max_num_repeat=None`). Seeds
are accepted and produce the same output. Voice cloning, reference audio,
description conditioning, distributed execution, quantization and KV cache
overrides are rejected.

```bash
python -m tensorrt_model_connect build /path/to/higgs-tts-2-3b-base \
  -o higgs.bundle --family higgs_audio_v2 --task audio_generation \
  --precision fp16 --max-sequence-length 512
trtmc generate-audio higgs.bundle --prompt 'Hello, this is a test.' \
  --max-new-tokens 32 --output speech.wav --runtime-root /path/to/runtime
```

Tests compare native prompt tokens and Unicode decoding to the published
processor; small mixed text/audio decoder stages and acoustic decoder stages to
the original model; full-checkpoint FP32 codebook tokens exactly; and native Task
and CLI waveforms numerically. A greedy fp16 decoder does not reproduce every
FP32 code, so the fp16 case feeds the FP32 reference codes back step by step and
bounds the mean KL divergence of the decoder logits from the reference logits
and their top-1 agreement over the freely chosen codes. Repeated requests and
recovery after invalid requests exercise the native lifecycle.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python3 -m pytest \
  families/higgs_audio_v2/tests --e2e-model higgs_audio_v2 -q
```

## Precision

`--precision fp16` (the default) runs the decoder projections, embeddings, rotary
embedding, attention and feed-forward blocks in fp16; the residual stream, the
RMS norms and the logits stay float32. `--precision fp32` keeps the whole
decoder in float32 (TF32 off), which reproduces the FP32 reference codes exactly.
Measured with TensorRT 11.5 (decoder step at the fixed 512-token capacity, and a
full request of 64 decoder steps, 56 audio frames, through the native runtime):

| Build | Decoder plan | Step B200 | Step B300 | Request B200 | Request B300 | Teacher-forced KL / top-1 (B200, B300) |
|---|---|---|---|---|---|---|
| fp32 | 20.0 GiB | 109.0 ms | 97.3 ms | 13.9 s | 12.4 s | 0 / 100% |
| fp16 | 10.0 GiB | 6.6 ms | 6.3 ms | 0.97 s | 0.78 s | 1.7e-5 / 99.3%, 1.7e-4 / 98.5% |

KL and top-1 compare the decoder logits with the FP32 Transformers logits over
12 held-out utterances and 64 steps of teacher-forced codes. The FP32 decoder
runs its GEMMs without tensor cores, so fp16 is 14x to 16x faster per request.
