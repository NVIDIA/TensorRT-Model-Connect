# Music Flamingo 2601

Build a BF16 TensorRT bundle from
[nvidia/music-flamingo-2601-hf](https://huggingface.co/nvidia/music-flamingo-2601-hf)
with the `musicflamingo` family and `audio_text_to_text` task.

`trtmc musicflamingo build MODEL -o BUNDLE` builds the bundle.
`trtmc musicflamingo run BUNDLE --audio WAV --prompt TEXT` accepts
16 kHz mono PCM16 WAV and emits text and token IDs as JSON.

The C and C++ Task interfaces accept one recording of interleaved 16 kHz PCM
and an optional text instruction. The encoder processes 30-second windows
with rotary time embeddings. Long recordings are capped at 20 minutes and the
prompt and generated tokens must fit the bundle's context. Select a larger
`max_sequence_length` when building a bundle for long recordings.

The E2E tests compare greedy token IDs and text against the pinned Transformers
model and check the answer against the generated WAV they pass to both runtimes.
The checkpoint license applies to the weights embedded in a user-built bundle.
