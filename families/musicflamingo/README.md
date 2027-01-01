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

## Quantization

`quantization="fp8"` (`--quantization fp8`; BF16 precision, the default stays
`none`) quantizes the original checkpoint while the decoder engine is built
(`quantization.py`). No FP8 or NVFP4 checkpoint of this model exists. Nothing
derived from the weights is stored: the FP8 weights and the activation scales
are computed on every build. As in the public audio-LLM recipes, only the
language model is quantized:

| Part | Precision |
|---|---|
| q, k, v, o, gate, up and down projections of the 28 decoder layers | FP8 W8A8: weight scale `amax / 448`, static input scale; biases added in FP32 |
| a projection whose input scale is above 20 times the median of its kind (for this checkpoint `down_proj` of layer 26, 92 times) | BF16 |
| audio encoder, projector, embedding, head, norms | BF16 |

The static input scales are calibrated during the build: the BF16 Transformers
model answers eight synthesized songs with instructions greedily (64 tokens) on
the build GPU, and each projection gets `amax / 448` of its largest input
(ModelOpt `FP8_DEFAULT_CFG` max statistic). This needs a CUDA GPU with room for
the BF16 model and adds about 15 s. The fused gate/up kernel is turned off.

TensorRT 11.5, one 30 s clip with an 879-row prompt, the decoder on the
2048-row cache, 128 decode steps run like the native runtime (medians of 5
interleaved rounds):

| GPU | Decode step BF16 / FP8 | Prompt | Request | Decoder plan |
|---|---|---|---|---|
| B200 | 4.97 / 3.81 ms (1.30x) | 27.2 / 22.4 ms (1.21x) | 677 / 524 ms (1.29x) | 13.2 / 7.2 GiB |
| B300 | 4.80 / 3.93 ms (1.22x) | 26.5 / 22.6 ms (1.17x) | 655 / 540 ms (1.21x) | 13.2 / 7.2 GiB |

On 15 held-out requests (synthesized songs and melodies, six clips of real
music and two speech clips, up to 70 s) teacher-forced along the FP32
Transformers answers (1,105 tokens), the FP8 bundle's mean KL divergence is
0.0043 to 0.0045 with 97.0% to 97.6% top-1 agreement; the BF16 bundle has
0.0005 and 98.1% to 98.6%, the Transformers BF16 model 0.0044 and 96.9%. No
non-finite logit occurred in these runs or in a noise and a silence clip
decoded until the 2048-row cache was full.

NVFP4 (block 16, `add_dynamic_quantize`, input scale = FP8 input scale / 6) on
the MLP projections, with the other projections FP8, was measured and is not
used: decode is 1.00x to 1.07x of FP8 and the KL divergence is 5.4 to 6.9 times
the FP8 value.
