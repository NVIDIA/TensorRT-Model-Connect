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

## Precision

BF16 bundles run every projection of the audio encoder, the projector and the
decoder, and the output head, as BF16 GEMMs with FP32 accumulation, as the
Transformers model does. Biases, normalization statistics, attention scores and
value products, the SwiGLU product and the logits stay FP32. With TensorRT 11.5
this is 3.5x to 3.6x faster in the encoder and 1.3x faster per decode step than
the earlier FP32 projection GEMMs (B200 and B300), and the decoder plan shrinks
from 18.6 to 13.2 GiB.
