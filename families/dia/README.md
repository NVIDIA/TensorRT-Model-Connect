# Dia

The `dia` family builds `nari-labs/Dia-1.6B-0626` and its published
`descript/dac_44khz` audio tokenizer as three TensorRT engines: the encoder and
the decoder in fp16 by default (`--precision fp32` is also supported; the norms
keep float32 statistics) and the DAC codec in FP32. It owns the
UTF-8 byte tokenizer, encoder, multichannel decoder, delayed EOS/BOS generation,
DAC codebook reconstruction, and 44.1 kHz mono waveform decoding.

Place the DAC snapshot in `CHECKPOINT/audio_tokenizer/`, including `config.json`
and `model.safetensors`. The test manifest pins both checkpoint revisions.
No remote model code is required.

The supported profile is one nonempty utterance with at most 256 text tokens,
and 17–128 new audio decoder steps. Speaker markers `[S1]` and `[S2]` follow the
published tokenizer. Generation uses greedy decoding with guidance scale one,
then flushes the nine-channel delay pattern before DAC decoding. The returned
waveform contains complete codec frames; the 15-step channel delay and EOS
consume part of the decoder-step budget. Set `max_new_tokens` explicitly when
using a shorter budget. The seed has no effect on greedy generation.

The `text_to_speech` Task takes the transcript, including its speaker markers.
Omit the language or pass `en`. The C11 table and header-only C++17 wrapper
return owned mono PCM at 44.1 kHz. Older `audio_generation` bundles can be
loaded with the updated runtime.

```bash
python -m tensorrt_model_connect build CHECKPOINT -o dia.bundle \
  --family dia --task text_to_speech --max-sequence-length 256
trtmc generate-audio dia.bundle --prompt '[S1] Hello, welcome to our show.' \
  --max-new-tokens 128 --output speech.wav
pytest families/dia/tests --e2e-model dia
```

Voice cloning, audio prompts, streaming, sampling, classifier-free guidance,
parallel sharding, and KV caching are outside this profile. Runtime
requests with unsupported fields fail before engine execution.

Validation compares every small-model encoder and decoder layer, multichannel
logits, and DAC waveforms under FP32. Full-checkpoint tests require exact native
codebook tokens and FP32 waveform agreement for the fp32 build, repeated
requests, invalid-request recovery, and command-line float WAV output. Greedy
decoding turns any rounding difference into a different continuation, so the
fp16 build is checked teacher-forced: on the upstream token sequence of every
prompt its decoder must pick the upstream token at nearly every generated step
and codebook, with a small mean KL divergence (see `tests/test_e2e.py`); the
FP8 build is checked the same way.
Native builds require ICU.

## Precision

One request of 128 decoder steps (encoder, 128 full-prefix decoder steps and
the DAC decoder; median, TensorRT 11.5), one decoder step, and plan size
(encoder and decoder):

| Build | Request B200 | Request B300 | Step B200 | Step B300 | Plans |
|---|---|---|---|---|---|
| fp32 | 1706 ms | 1599 ms | 13.08 ms | 12.16 ms | 6149 MiB |
| fp16 (default) | 291 ms (5.9x) | 277 ms (5.8x) | 2.05 ms | 1.88 ms | 3078 MiB |

Teacher-forced on the upstream FP32 greedy token sequences of 24 short phrases
of the WikiText-2 `test` split (128 steps), the fp16 decoder agrees with the
upstream top-1 token at 99.97 % (B200) and 99.94 % (B300) of the 2328 generated
steps x 9 codebooks, with a mean KL of 1.9e-5 and 4.7e-5. Running free, greedy
decoding reproduces the FP32 tokens exactly for 15 (B200) and 9 (B300) of the
24 phrases; no output is non-finite.

## Quantization

`--quantization fp8` quantizes the original checkpoint at build time; FP8
weights are never stored. The self-attention query, key, value and output
projections, the cross-attention projections and the fused gate/up and down
projections of the 12 encoder and 18 decoder layers get per-tensor FP8 weights
(amax / 448, floor 2^-24) and static activation scales from
`fp8_activation_scales.json`, calibrated with ModelOpt `FP8_DEFAULT_CFG` (max)
while the upstream model generates speech for 64 short phrases of the
WikiText-2 `train` split (`calibrate_fp8_scales.py`). 251 of the 252
projections are quantized: the down projection of encoder layer 11 has an input
scale more than 20x the median of its kind and stays fp16. The byte and audio-token
embeddings, the norms, the attention products, the multichannel logits head
and the DAC codec are not quantized. The plan holds FP8 GEMM kernels for every
quantized projection (fused query/key/value and gate/up kernels included).

| Build | Request B200 | Request B300 | Step B200 | Step B300 | Plans |
|---|---|---|---|---|---|
| fp16 | 291 ms | 277 ms | 2.05 ms | 1.88 ms | 3078 MiB |
| fp16 + FP8 | 250 ms (1.17x) | 238 ms (1.16x) | 1.74 ms (1.18x) | 1.55 ms (1.21x) | 1585 MiB |

Teacher-forced on the same 24 phrases (see Precision), the FP8 decoder agrees
with the upstream top-1 token at 98.97 % (B200) and 98.92 % (B300) of the
steps and codebooks, with a mean KL of 0.0085 on both, against 99.97 % and
1.9e-5 for fp16. Running free, every phrase leaves the FP32 token sequence at
some step, as fp16 does for some of them. Activation scales x0.3 drop the
agreement to 77 % (KL 0.80). Keeping the attention output projections in fp16
lowers the KL to 0.0061 but leaves only a 1.11x request speedup (B200).
