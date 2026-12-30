# Moonshine Tiny transcription

The `moonshine` family builds
[`moonshine-ai/moonshine-tiny`](https://huggingface.co/moonshine-ai/moonshine-tiny)
at revision `390624ed33d594443aa4aa221f5b9f283b545b5a` as a single-GPU FP32
TensorRT bundle with two engines: the raw-waveform encoder and the cached
speech decoder. The `transcription` Task accepts one clip of 16 kHz mono audio
of at most 16 seconds (zero padded to the fixed input profile) and returns the
greedy English transcript tokens and text. `max_new_tokens` is limited by the
bundle's `max_sequence_length`.

```bash
python -m tensorrt_model_connect build moonshine-ai/moonshine-tiny \
  --revision 390624ed33d594443aa4aa221f5b9f283b545b5a --family moonshine \
  --task transcription --precision fp32 --tensor-parallel-size 1 \
  --max-sequence-length 128 --output moonshine-tiny.bundle
```

The E2E case compares the transcript tokens with the Transformers FP32 model.
Set `TRTMC_MOONSHINE_MODEL_DIR` to the checkpoint directory and
`TRTMC_RUNTIME_ROOT` to the directory with the runtime libraries, then run:

```bash
PYTHONPATH=core/builder:. python -m pytest families/moonshine/tests/test_e2e.py \
  --e2e-testcase moonshine-tiny-greedy -q
```

## FP8 quantization (not shipped)

`--quantization` accepts only `none`, and FP8 was not measured. Moonshine Tiny
has 27.1M parameters: width 288, six encoder and six decoder layers, MLP width
1,152, and a 32,768-token embedding (9.4M parameters, 35%) that also serves as
the output projection. The encoder sees at most 665 frames for 16 seconds of
audio, and each decoder step multiplies one row through 288-wide matrices, so
the GEMMs are far too small for FP8 to shorten the request in a useful way. No
FP8 or NVFP4 checkpoint of Moonshine is published. The family builds FP32
only; a 16-bit build would be the first step to a faster engine.
