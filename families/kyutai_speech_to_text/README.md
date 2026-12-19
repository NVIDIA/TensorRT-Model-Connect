# Kyutai STT 2.6B English

This family builds the [Transformers checkpoint](https://huggingface.co/kyutai/stt-2.6b-en-trfs) into a single-GPU FP32 bundle for `speech_transcription`. It executes the Mimi encoder and greedy text decoder with TensorRT and returns text and the generated decoder IDs. See [ASSET_LICENSES.md](../../ASSET_LICENSES.md) for the validation recording.

```bash
python -m tensorrt_model_connect build kyutai/stt-2.6b-en-trfs --output kyutai.bundle
trtmc transcribe kyutai.bundle --input mono-24k.wav --runtime-root /opt/trtmc/lib
```

Provide normalized 24 kHz mono PCM with English speech. The default bundle accepts up to 55.5 seconds. With a shorter `--max-sequence-length`, input capacity is that many 80 ms frames minus 4.5 seconds of model-required silence.
