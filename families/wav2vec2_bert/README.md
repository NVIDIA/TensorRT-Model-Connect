# W2v-BERT spectral frame features

This family builds the W2v-BERT 2.0 encoder (`Wav2Vec2BertModel`,
`facebook/w2v-bert-2.0` at revision
`da985ba0987f70aaeb84a80f2851cfac8c697a7b`) for the
`spectrogram_to_frame_features` Task: normalized stacked mel frames in (160
values per frame, as `SeamlessM4TFeatureExtractor` produces them), one
`last_hidden_state` row of width 1024 per frame out. One fp32 TensorRT engine
holds the feature projection and the 24 relative-key conformer layers.

## Build and run

```bash
python -m pip install -r families/wav2vec2_bert/requirements.txt
python -m tensorrt_model_connect build facebook/w2v-bert-2.0 \
  --revision da985ba0987f70aaeb84a80f2851cfac8c697a7b \
  --precision fp32 --max-sequence-length 99 -o w2v-bert-2.0.bundle
```

- The Task is served through the C and C++ SDK (`trtmc/features.h`,
  `trtmc/features.hpp`, `SpectrogramToFrameFeatures`); the `trtmc` CLI has no
  command for it. Raw waveform preprocessing and ASR heads are not part of this
  family.
- `--max-sequence-length` is the exact number of frames of every request (1 to
  512, default 99; 99 frames are 2 s of 16 kHz audio). A request with another
  frame count or a non-finite value is refused.
- Precision: fp32 only, the checkpoint's stored precision; TF32 is disabled.
  Batching, parallelism and `--kv-cache-size` are refused.

## Validation

`tests/test_e2e.py` builds the manifest bundle (99 frames), runs 2 s of a
LibriSpeech `test-clean` clip and its time-reversed copy through the C++ SDK
(`tests/cpp/test_runtime.cpp`) and compares the frame features with
Transformers' `Wav2Vec2BertModel` in fp32 (eager attention, TF32 off): maximum
absolute error at most 1e-4 and per-frame cosine at least 0.99999.

```bash
TRTMC_BINARY=<build>/trtmc TRTMC_RUNTIME_ROOT=<build> TRTMC_NATIVE_BUILD_DIR=<build> \
  python -m pytest families/wav2vec2_bert/tests --e2e-model wav2vec2_bert -q
```

## Quantization

FP8 and NVFP4 are not used, and the builder refuses quantization. The encoder
has about 0.6B parameters (24 layers, width 1024), but at the manifest's 99
frames per request and batch 1 every projection is a GEMM with 99 rows, so the
time goes to kernel launches and small GEMMs, not to weight reads. There is no
16-bit build for FP8 to start from. The closest measured precedent is
wav2vec2: FP8 on the fp16 graph of `facebook/wav2vec2-base-960h` was only
1.01x to 1.02x faster on B200 and 1.05x to 1.08x on B300, changed 13% of the
transcripts against the reference model and failed the exact E2E transcript
check, so it was not shipped (see `families/wav2vec2/README.md`). NVFP4 saves
weight reads only, which do not bound this encoder. Not measured on GPU for
this family.
