# Qianfan-OCR

The family builds [baidu/Qianfan-OCR](https://huggingface.co/baidu/Qianfan-OCR)
for the `images_text_to_text` Task. Its native TensorRT runtime processes one
request at a time with greedy decoding. The default build uses BF16; FP32 is
available. Use `max_sequence_length` to size the prompt and generation budget.

The family follows the checkpoint's bicubic dynamic tiling and image
normalization, then inserts the projected vision tokens into the ChatML
sequence before Qwen3 prefill and cached decoding.

In BF16 builds the vision transformer and projector multiply BF16 operands
with FP32 accumulation and add the bias in FP32. With TensorRT 11.5 one
448x448 tile takes 1.7 ms on B200 and 1.5 ms on B300 (16.6 and 14.5 ms with
FP32 GEMMs).

```bash
trtmc build --model-dir /path/to/qianfan-ocr --output qianfan-ocr.bundle
trtmc run qianfan-ocr.bundle --image document.png --prompt "Read all visible text." --max-new-tokens 256
```

The family E2E cases use the pinned Transformers Qianfan-OCR implementation.
See [ASSET_LICENSES.md](../../ASSET_LICENSES.md) for the synthetic OCR images.

## Quantization

```bash
trtmc build baidu/Qianfan-OCR -o qianfan-ocr-fp8.bundle --quantization fp8
```

No FP8 or NVFP4 checkpoint of Qianfan-OCR exists, so `--quantization fp8`
quantizes the original BF16 checkpoint while it builds the prefill and decode
engines (`quantization.py`); FP8 weights are never stored. The default stays
unquantized. The recipe follows the VLM guideline of ModelOpt (language model
only, static per-tensor scales, max calibration):

| Part | Precision |
|---|---|
| q, k, v, o, gate, up and down projections of the 36 Qwen3 layers | FP8 W8A8: weight scale `amax / 448`, static input scale, BF16 Dequantize |
| `down_proj` of layers 6, 16 and 34 (input scale above 20 times the median of its kind) | BF16 |
| Vision transformer, projector, embedding, head, norms, attention | unchanged |

The input scales in `fp8_activation_scales.json` come from ModelOpt
`FP8_DEFAULT_CFG` over 192 rendered news pages (cnn_dailymail validation
articles, read back as the forced answer) and 64 COCO validation images with a
news passage as the forced answer (`calibrate_scales.py`). The file is keyed by
the language-model config and the first values of the final norm weight; other
checkpoints raise and point to the calibration tool. The fused gate/up kernel
is turned off in FP8 builds.

TensorRT 11.5, default build (8192-row cache), engines timed one at a time
(medians), BF16 default / FP8:

| GPU | Decode step, 1600 / 3400 cached rows | Prefill, 1600 / 3400 rows | Prefill + decode plans |
|---|---|---|---|
| B200 | 5.51 / 4.56 ms (1.21x), 7.73 / 6.78 ms (1.14x) | 18.0 / 12.4 ms (1.45x), 37.9 / 26.9 ms (1.41x) | 16.5 / 9.9 GiB |
| B300 | 4.93 / 4.43 ms (1.11x), 7.03 / 6.51 ms (1.08x) | 15.8 / 11.2 ms (1.41x), 31.7 / 21.4 ms (1.48x) | 16.5 / 9.9 GiB |

Against the FP32 Transformers model on 35 held-out images (24 rendered news
pages, 6 COCO photos, the 5 document images of the checkpoint and this
family; 2128 teacher-forced tokens of the FP32 greedy answers; the
calibration data is not reused), the FP8 engines have a mean KL divergence of
0.0021 to 0.0022 and 99.3% to 99.4% top-1 agreement (BF16 engines: 0.00007 to
0.00009 and 99.9%); 27 of 35 64-token greedy answers are identical to the FP32
model (BF16 engines: 32). No non-finite logit occurred.

The FP8 E2E cases (`manifests/qianfan-ocr-fp8.json`) require the visible text,
every native token within 4.0 logit of the FP32 Transformers top logit when the
model is forced through the native tokens, and a mean KL divergence of the
decoder engines below 0.02 on a 64-token teacher-forced image description (FP8:
0.0067 to 0.0089; activation scales times 0.3: 0.085 to 0.130; times 0.1: 8.2
to 8.5).

NVFP4 (block 16, `add_dynamic_quantize`, input scale = FP8 input scale / 6,
same data) is not added: with gate, up and down in NVFP4 and attention in FP8
the decode step is as fast as FP8 (B200 0.98x, B300 1.00x) and prefill 1.1x
to 1.3x faster, but the mean KL divergence is 0.015 (7 times FP8, top-1 97.5% to
97.8%); with every projection in NVFP4 it is 0.022 (10 times FP8) and decode is
0.94x to 0.96x of FP8.
