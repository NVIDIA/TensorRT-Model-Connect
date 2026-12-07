# Qwen2-Audio

[Qwen/Qwen2-Audio-7B-Instruct](https://huggingface.co/Qwen/Qwen2-Audio-7B-Instruct)
uses the C++ `trtmc::AudioTextToText` Task. Supply 16 kHz interleaved PCM and an
optional text instruction as ordered parts of a user message. Clips may be up
to 30 seconds each. The family uses greedy generation, with `max_new_tokens`
limiting the output within the bundle's context window. By default it uses up
to 128 output tokens.

Build a TensorRT BF16 bundle on one GPU with `family=qwen2_audio` and
`task=audio_text_to_text`. The family owns the Whisper-style frontend and audio
encoder, Qwen2 decoder, and ChatML tokenizer. Its E2E checks the generated
token IDs and text against the pinned Hugging Face Transformers checkpoint.
The test audio is listed in [ASSET_LICENSES.md](../../ASSET_LICENSES.md).

BF16 bundles run every projection of the audio encoder, the projector and the
decoder, and the output head, as BF16 GEMMs with FP32 accumulation, like the
Transformers BF16 model; projection biases, normalization statistics, attention
scores and the SwiGLU product stay FP32. With TensorRT 11.4 this takes the
encoder from 49.9 to 13.7 ms per 30 s chunk on B200 (46.7 to 13.0 ms on B300),
the decode step from 6.20 to 4.59 ms (6.05 to 4.54 ms) and a request (one clip,
a 217-row prompt, 64 tokens) from 516 to 342 ms (499 to 332 ms); the decoder
plan shrinks from 20.1 to 13.3 GiB. On 80 LibriSpeech test-clean clips the word
error rate is 8.7% (FP32 GEMMs: 8.9%, Transformers BF16: 8.3%).

## Quantization

`quantization="fp8"` (BF16 precision; the default stays `none`) quantizes the
original checkpoint while the decoder engine is built (`quantization.py`); FP8
weights are never stored. No FP8 or NVFP4 checkpoint of this model exists. As
in the public audio-LLM recipes, only the language model is quantized:

| Part | Precision |
|---|---|
| q, k, v, o, gate, up and down projections of the 32 decoder layers | FP8 W8A8: weight scale `amax / 448`, static input scale; biases added in FP32 |
| `down_proj` of layer 8 (input scale 52 times the median of its kind) | BF16 |
| audio encoder, projector, embedding, head, norms | BF16 |

The input scales in `fp8_activation_scales.json` come from ModelOpt
`FP8_DEFAULT_CFG` over 256 LibriSpeech validation-clean clips with
instructions and teacher-forced transcripts (`calibrate_scales.py`). The file
is keyed by the decoder config and the first values of the final norm weight;
other checkpoints raise. The fused gate/up kernel is turned off.

TensorRT 11.4, decode step under a CUDA graph at cache row 257 of 2048, a
217-row prompt (one clip and an instruction), and a request of one 30 s
encoder chunk, that prompt and 64 tokens (medians of 7 interleaved rounds):

| GPU | Decode BF16 / FP8 | Prompt | Request | Decoder plan |
|---|---|---|---|---|
| B200 | 4.59 / 3.79 ms (1.21x) | 12.0 / 10.1 ms (1.18x) | 342 / 292 ms (1.17x) | 13.3 / 7.3 GiB |
| B300 | 4.54 / 3.69 ms (1.23x) | 11.2 / 9.6 ms (1.16x) | 332 / 278 ms (1.19x) | 13.3 / 7.3 GiB |

On 80 LibriSpeech test-clean clips (none used for calibration) with
"Transcribe the speech in this recording. Reply with the transcript only.",
the FP8 bundle's word error rate is 7.6% (BF16 bundle 8.7%, Transformers BF16
8.3%); teacher-forced along the Transformers transcripts the mean KL divergence
is 0.0023 with 99.3% top-1 agreement (BF16 bundle: 0.00016 and 99.8%). No
non-finite logit occurred in these runs or in noise and silence clips decoded
until the 2048-row cache was full.

NVFP4 (block 16, `add_dynamic_quantize`, input scale = FP8 input scale / 6) was
measured on B300 (40 clips) and is not used: it is not faster than FP8 (decode
0.98x to 0.99x) and has 7.9 to 8.9 times the FP8 KL, with a word error rate of
11.1% to 11.6%.
