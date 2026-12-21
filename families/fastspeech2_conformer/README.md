# FastSpeech2-Conformer

`espnet/fastspeech2_conformer` implements `text_to_speech` with the publisher-recommended companion `espnet/fastspeech2_conformer_hifigan`, revision `70d3712097eca74aa6782a9f5d7e46203a0f7f04`. Provision that checkpoint under `CHECKPOINT/vocoder`. The FP32 native path includes English dictionary phonemization, all acoustic and variance-prediction layers, predicted-duration expansion, the spectrogram decoder/postnet, and the complete HiFi-GAN vocoder. Output is mono PCM at 22050 Hz. The companion's `normalize_before=false` leaves its absent mean/scale buffers unused.

The initial profile accepts one English utterance on one GPU, up to 128 phoneme IDs including EOS and 4096 predicted mel frames. Omitted language means English; explicit language is `en`. The native frontend accepts ASCII CMU dictionary words, internal apostrophes, whitespace, and single `,.?!` punctuation followed by whitespace or end of input. Words requiring part-of-speech-dependent pronunciation and words outside the provisioned dictionary are rejected. Numbers, abbreviations containing periods, symbol expansion, and neural pronunciation prediction are outside this initial profile. Runtime never imports Python or invokes an external phonemizer.

Install `requirements.txt` and provision NLTK `cmudict`, `averaged_perceptron_tagger`, and `averaged_perceptron_tagger_eng` before building. The builder reads the official g2p-en dictionary and excludes its homographs; its accepted vocabulary is retained in the bundle. The validation corpus data was pinned to `nltk/nltk_data` revision `550b6625bcef1f2abff2ff770a5a0d272c9c6b2a`. CMU dictionary licensing and attribution remain available in the provisioned corpus.

Build with `trtmc build CHECKPOINT --family fastspeech2_conformer --task text_to_speech --precision fp32 --output model.bundle`. Select `pytest families/fastspeech2_conformer/tests --e2e-model fastspeech2_conformer` with `TRTMC_FASTSPEECH2_CONFORMER_MODEL_DIR`, `TRTMC_NATIVE_BUILD_DIR`, `TRTMC_RUNTIME_ROOT`, and `NLTK_DATA` set. Two full public-SDK waveform comparisons use the original Transformers tokenizer, complete acoustic model and pinned companion vocoder independently. Unit checks cover pronunciation, duration expansion and invalid profile handling.

Run the native pronunciation and duration-expansion checks from a CMake build
configured with `TRTMC_BUILD_TESTS=ON`.

```sh
cmake --build build --target test_fastspeech2_conformer_math
ctest --test-dir build -R '^fastspeech2_conformer_math$' --output-on-failure
```
