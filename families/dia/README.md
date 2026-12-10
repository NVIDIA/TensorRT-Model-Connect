# Dia

The `dia` family builds `nari-labs/Dia-1.6B-0626` and its published
`descript/dac_44khz` audio tokenizer as three FP32 TensorRT engines. It owns the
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
  --family dia --task text_to_speech --precision fp32 --max-sequence-length 256
trtmc generate-audio dia.bundle --prompt '[S1] Hello, welcome to our show.' \
  --max-new-tokens 128 --output speech.wav
pytest families/dia/tests --e2e-model dia
```

Voice cloning, audio prompts, streaming, sampling, classifier-free guidance,
parallel sharding, KV caching, and quantization are outside this profile. Runtime
requests with unsupported fields fail before engine execution.

Validation compares every small-model encoder and decoder layer, multichannel
logits, and DAC waveforms under FP32. Full-checkpoint tests require exact native
codebook tokens and FP32 waveform agreement, repeated requests, invalid-request
recovery, and command-line float WAV output. Native builds require ICU.
