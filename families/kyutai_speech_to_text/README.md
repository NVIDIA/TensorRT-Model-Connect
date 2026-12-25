# Kyutai STT 2.6B English

This family builds the [Transformers checkpoint](https://huggingface.co/kyutai/stt-2.6b-en-trfs) into a single-GPU bundle for `speech_transcription`. It executes the Mimi encoder and greedy text decoder with TensorRT and returns text and the generated decoder IDs. See [ASSET_LICENSES.md](../../ASSET_LICENSES.md) for the validation recording.

```bash
python -m tensorrt_model_connect build kyutai/stt-2.6b-en-trfs --output kyutai.bundle
trtmc transcribe kyutai.bundle --input mono-24k.wav --runtime-root /opt/trtmc/lib
```

Provide normalized 24 kHz mono PCM with English speech. The default bundle accepts up to 55.5 seconds. With a shorter `--max-sequence-length`, input capacity is that many 80 ms frames minus 4.5 seconds of model-required silence.

## Precision

bf16 is the default (`--precision bf16`); `--precision fp32` builds the FP32 decoder, which
matches the FP32 Transformers model token for token. In the bf16 build only the decoder
projections, the LM head and the embedding table run in bf16: norms, rotary, attention,
residual sums and every engine input and output stay FP32, so the runtime is the same for both
precisions. The Mimi encoder stays FP32 in both, because its codes are discrete choices.

TensorRT 11.5, decoder step GPU time (one 80 ms frame), bf16 against
FP32 (B200 / B300): 3.26 / 3.16 ms against 4.26 / 4.17 ms (1.31x / 1.32x); a 20 s request
1.01 / 0.98 s against 1.31 / 1.29 s. The decoder plan takes 4.9 GiB instead of 9.8 GiB. On 80
LibriSpeech test clips of 2 to 20 s (40 `clean`, 40 `other`; 10,586 decoder steps
teacher-forced on the FP32 model's greedy output) the bf16 build has a KL divergence of 9.5e-6
against the FP32 model, top-1 agreement 99.95%, 95% of the transcripts equal to the FP32
model's, the same word error rate against the reference text (3.2%) and no non-finite logit.
