# CLVP text to speech

The CLVP family builds `susnato/clvp_dev` revision
`5dee0e6a8386f5abe33e6df17da708f02e659eaf` for the `text_to_speech` Task.
It generates acoustic candidates with the converted TorToiSe decoder, ranks
them using CLVP, and synthesizes mono 24 kHz PCM through diffusion and UnivNet.
The TensorRT bundle contains five FP32 engines and a fixed synthetic voice.

The initial profile supports batch one on a single GPU, normalized ASCII
English with numbers spelled out, and up to 160 text tokens
and 256 acoustic codes. The optional `seed` configuration is an integer in
`[0, 4294967295]`, with a default of zero. Requests that do not finish within
the acoustic limit fail explicitly.

Build the family with the public Python API using the checkpoint snapshot and
`BuildRequest(..., family="clvp", task="text_to_speech", precision="fp32")`.
The builder resolves the original diffusion, vocoder, and synthetic voice
weights from `jbetker/tortoise-tts-v2` revision
`b20a372926b4d6132bcec0a7087f5dd14c8d9e10`. The snapshots can be staged in the
Hugging Face cache before an offline build. Use the public C or C++ Task or the
CLI to run the resulting bundle.

```bash
trtmc generate-audio clvp.bundle --prompt "The sun is shining today." \
  --language en --set seed=42 --output speech.wav
```

See [NOTICE](NOTICE) for the TorToiSe, LVCNet and UnivNet source and licenses.
The manifest pins both weight repositories. The upstream reference excerpts
are checked in with their source revision and attribution.
The E2E compares the native waveform with Transformers CLVP and the original
TorToiSe diffusion, synthetic voice, and UnivNet components.

## FP8 quantization (not shipped)

FP8 was measured and is not offered. TensorRT 11.5, batch 1, engine time of one
request with 100 acoustic codes per candidate (2 x 101 decoder steps, 2 scorer
calls, the latent pass, the conditioner, 64 denoiser calls and the vocoder).
fp16 exports the decoder, scorer and denoiser with fp16 matmuls and
convolutions (norms and softmax fp32); FP8 adds per-tensor FP8 weights and
static activation scales (max calibration on 6 other prompts) to the 180
attention and MLP projections of the decoder on top of fp16:

| GPU | fp32 (default) ms | fp16 ms | fp16 + FP8 decoder ms | FP8 vs fp16 |
|---|---|---|---|---|
| B200 | 1648 | 393 | 368 | 1.07x |
| B300 | 1431 | 370 | 352 | 1.05x |

With the default fp32 engines the decoder is 58% and the denoiser 39% of one
CLI request on B200 (894 ms). Against the fp32 engines on 6 held-out prompts
(102 teacher-forced decoder positions, 36 scorer pairs, 12 denoiser calls):

| Build | Decoder top-1 agreement | Same seeded sample | Decoder KL mean / max | Scorer ranking | Denoiser error max |
|---|---|---|---|---|---|
| fp16 | 98% | 92% | 0.00001 / 0.0001 | 100% | 0.1% |
| fp16 + FP8 decoder | 90% | 46% | 0.004 / 0.025 | 100% | 0.1% |

FP8 is not shipped: it is only 1.05x to 1.07x faster than fp16 (the gain
over fp32 comes from fp16), it changes the next-code choice at 10% of the
decoder positions, and the E2E compares a seeded waveform with the fp32
reference, which a reduced-precision decoder cannot match: with seed 42 the
fp16 build already samples other codes (49920 instead of 55552 samples on
the E2E prompt). A reduced-precision build first needs an E2E based on
teacher-forced logits, CLVP ranking and diffusion on fixed codes.
