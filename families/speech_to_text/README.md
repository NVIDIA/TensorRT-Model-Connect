# Speech2Text small LibriSpeech ASR

This family supports [facebook/s2t-small-librispeech-asr](https://huggingface.co/facebook/s2t-small-librispeech-asr)
through the `speech_transcription` Task and the `transcribe` CLI. It accepts
one mono 16 kHz English audio clip from 25 ms to 30 seconds.

The FP32 TensorRT bundle contains a convolutional subsampler and transformer
encoder, plus a cached autoregressive decoder. The runtime extracts
utterance-normalized log-Mel features and applies the checkpoint's five-beam
search. No Python process is needed for inference. Only single-GPU TensorRT
builds are supported, unquantized or FP8 (see below).

The premerge case compares the CLI transcript and token IDs against the
pinned Transformers model and checks both SDK entry points. See
[ASSET_LICENSES.md](../../ASSET_LICENSES.md) for the LibriSpeech fixture.

## FP8 quantization

`--quantization fp8` (with the only precision, `fp32`) quantizes the original
checkpoint while the engines are built; no FP8 weights are stored. No FP8
checkpoint of Speech2Text exists, so the recipe follows the public audio FP8
recipes and the whisper family: the encoder and decoder linears W8A8.

| Part | Precision |
|---|---|
| q, k, v and out projections of the encoder self-attention and of the decoder self- and cross-attention, fc1 and fc2 of all 12 encoder and 6 decoder layers | FP8 e4m3: per-tensor weight scale (`amax / 448`), static per-tensor input scale, fp32 Dequantize (the GEMM writes fp32) |
| convolution subsampler, embeddings and positions, layer norms, ReLU, attention products and softmax, output projection | fp32 |

The input scales are `max(abs(input)) / 448` over 192 LibriSpeech validation
clips (96 clean, 96 other) transcribed with the checkpoint's five-beam search
(`calibrate_fp8_scales.py`), stored in `fp8_activation_scales.json`. No scale is
above 20 times the median of its kind. Attention is built from explicit matmuls
here, so the attention output projections quantize too. The engine inputs and
outputs, the KV cache and the runtime are the same as in the fp32 bundle.

TensorRT 11.5, batch 1 (the encoder always runs the padded 30 s, 750 frames;
a request runs one decoder step per live beam and token, up to 5 per token):

| GPU | Encoder fp32 / FP8 | Decoder step fp32 / FP8 | Request, 22 tokens (test-clean mean) | Request, 100 tokens |
|---|---|---|---|---|
| B200 | 1.75 / 0.90 ms (1.94x) | 0.335 / 0.315 ms (1.06x) | 39.0 / 35.9 ms (1.09x) | 169 / 158 ms (1.07x) |
| B300 | 1.67 / 0.86 ms (1.94x) | 0.306 / 0.324 ms (0.94x) | 35.7 / 36.9 ms (0.97x) | 155 / 163 ms (0.95x) |

The request times are the encoder plus five decoder steps per token. The
one-row decoder steps are bound by launches, not by weight reads, so FP8 gains
little there. The bundle is 55 MiB instead of 125 MiB; 84 of 129 encoder plan
layers and 68 of 96 decoder plan layers are FP8. On 120 LibriSpeech test clips
(80 clean, 40 other) the FP8 WER is 3.75% against 3.71% for Transformers fp32
and the fp32 engine, 116 transcripts are identical, and no output is
non-finite, on B200 and B300. The FP8 E2E case requires the exact Transformers
transcript and bounds the teacher-forced KL against Transformers at 0.005
(measured 0.00034); activation scales scaled by 0.3 give 0.039 and fail, scaled
by 0.1 they give 5.6 and a wrong transcript.

Running the projections as fp16 GEMMs instead (not done) makes the encoder
1.8x faster but the decoder step 0.87x to 0.95x, so it does not shorten a
request. NVFP4 was not tried: the decoder steps are launch bound and the
encoder GEMMs have 750 rows.
