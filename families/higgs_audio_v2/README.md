# Higgs TTS 2

This family owns `bosonai/higgs-tts-2-3b-base` at revision
`d80c511612b3040ff2877ce3d408747df1739f11`, with
`bosonai/higgs-audio-v2-tokenizer` at
`815a03f1b57dcb5ae918db415f22cd0c8a6f0f54` in the checkpoint's
`audio_tokenizer/` directory. Both components use FP32 TensorRT execution.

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
  --precision fp32 --max-sequence-length 512
trtmc generate-audio higgs.bundle --prompt 'Hello, this is a test.' \
  --max-new-tokens 32 --output speech.wav --runtime-root /path/to/runtime
```

Tests compare native prompt tokens and Unicode decoding to the published
processor; small mixed text/audio decoder stages and acoustic decoder stages to
the original model; full-checkpoint codebook tokens exactly; and native Task and
CLI waveforms numerically. Repeated requests and recovery after invalid requests
exercise the native lifecycle.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python3 -m pytest \
  families/higgs_audio_v2/tests --e2e-model higgs_audio_v2 -q
```
