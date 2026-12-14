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
