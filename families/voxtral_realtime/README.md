# Voxtral Realtime

`mistralai/Voxtral-Mini-4B-Realtime-2602` supports the `speech_transcription` task for complete 16 kHz PCM recordings. The runtime averages interleaved channels and the model selects the language automatically. The default BF16 TensorRT bundle fits recordings up to 26.08 seconds. A shorter `max_sequence_length` reduces the recording capacity by 80 ms per decoder row.

The audio engine applies the causal convolutional frontend, sliding-window attention, and projector. The decoder adds each projected audio row to the preceding token embedding and applies the checkpoint's delay conditioning. The runtime keeps keys and values for the duration of the recording and resets them on the next request.

The pinned E2E case rebuilds the bundle and transcribes a complete LibriSpeech recording. It compares the public task response with Transformers and the corpus transcript. The FP8 case also bounds the mean KL divergence of the bundle's decoder, teacher-forced along the Transformers transcript, by `tests/thresholds/voxtral-realtime-fp8-librispeech.json` (measured 0.00009; activation scales times 0.1 or 0.3 give 1.8 and 0.35 and fail).

## Quantization

`quantization="fp8"` (BF16 builds; the default stays `none`) quantizes the original checkpoint while the decoder engine is built (`quantization.py`); FP8 weights are never stored. No FP8 or NVFP4 checkpoint of this model exists. As in the public audio-LLM recipes, only the language model is quantized:

| Part | Precision |
|---|---|
| q, k, v, o, gate, up and down projections of the 26 decoder layers | FP8 W8A8: weight scale `amax / 448`, static input scale |
| `down_proj` of layer 17 (input scale more than 20 times the median of its kind) | BF16 |
| audio encoder, projector, delay-conditioning projections, tied embedding and head, norms | BF16 |

The input scales in `fp8_activation_scales.json` come from ModelOpt `FP8_DEFAULT_CFG` over 256 LibriSpeech validation-clean clips: each clip is transcribed greedily by the float32 checkpoint, then the delayed prompt and the transcript run teacher-forced through it (`calibrate_scales.py`). The file is keyed by the decoder config and the first values of the final norm weight; other checkpoints raise. The FP8 Dequantize writes BF16; the fused gate/up kernel is turned off.

TensorRT 11.5, default capacity (375 rows), the 23.3 s LibriSpeech clip of the E2E case through the native CLI (`setup + prefill + decode`, median of 7 runs), and the decoder step on the GPU alone:

| GPU | Request BF16 / FP8 | Decoder step | Decoder plan |
|---|---|---|---|
| B200 | 1504 / 1300 ms (1.16x) | 3.27 / 2.69 ms (1.21x) | 6.40 / 3.61 GiB |
| B300 | 1605 / 1433 ms (1.12x) | 3.06 / 2.57 ms (1.19x) | 7.15 / 4.36 GiB |

On 80 LibriSpeech test-clean clips (none used for calibration) the FP8 bundle's word error rate is 2.81%, equal to the BF16 bundle and to Transformers float32, and all 80 transcripts equal the Transformers ones; teacher-forced along the float32 transcripts the mean KL divergence is 0.00012 with 99.9% top-1 agreement (BF16 bundle: 0.00001 and 99.99%). No non-finite logit occurred.

NVFP4 (block 16, `add_dynamic_quantize`, input scale = FP8 input scale / 6) was measured and is not used: with the MLP in NVFP4 (attention FP8) the request is as fast as FP8 (1.00x on B200 and B300) at 4.8 times the FP8 KL; with all projections in NVFP4 it is 0.97x (B200) and 0.95x (B300) of FP8 at 28 times the FP8 KL (word error rate 2.96%).
