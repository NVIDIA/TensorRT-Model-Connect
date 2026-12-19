# HunYuanVL (HunyuanOCR)

This family builds [tencent/HunyuanOCR](https://huggingface.co/tencent/HunyuanOCR)
(`HunYuanVLForConditionalGeneration`) for the `images_text_to_text` Task on the TensorRT
backend: a vision engine that encodes one image per call and a decoder engine for prompt
chunks and greedy decoding with a KV cache. The default precision is bf16, the released
weights; `--precision fp32` builds the same graphs in float32 with TF32 off.

## Quantization

`--quantization fp8` quantizes the original checkpoint while the decoder engine is built;
FP8 weights are never stored. The query, key, value, output, gate, up and down projections of
all 24 decoder layers get per-tensor FP8 weights (amax / 448, floor 2^-24) and static
activation scales from `fp8_activation_scales.json`, calibrated with ModelOpt
`FP8_DEFAULT_CFG` (max) on 64 pages of the FUNSD `train` split (`nielsr/funsd`, revision
`7e7eeeedd84ce86540eb83cbbf7c75a3fcc7c7a5`) transcribed by greedy `generate`
(`calibrate_fp8_scales.py`). The down projection of layer 0 is an outlier (input scale above
20x the median of its kind) and stays bf16. The vision engine, the embedding, the norms, the
attention products and the logits are not quantized. The default stays unquantized; a
checkpoint that is already quantized, or a model config without a scale table, is refused.

TensorRT 11.4, median request time over the six E2E requests and 30 FUNSD `test` pages
(about 280 generated tokens per request):

| Build | B200 | B300 | Bundle |
|---|---|---|---|
| bf16 (default) | 1212 ms | 1115 ms | 2427 MiB |
| bf16 + FP8 | 1180 ms (1.03x) | 1066 ms (1.05x) | 2040 MiB (-16%) |

Character error rate against the Transformers float32 model (same on B200 and B300):

| Build | 30 FUNSD `test` pages | All 36 requests |
|---|---|---|
| Transformers bf16 | - | 8.9% |
| bf16 (default) | 9.0% | 9.1% |
| bf16 + FP8 | 8.6% | 11.4% |

Most of the FP8 difference on the 36 requests comes from one E2E request whose float32 answer
stops after a short preamble, where the FP8 build goes on to transcribe the receipt, and from
the layout-box request, where the bf16 build also differs. The FP8 E2E case (`hunyuanocr-fp8`)
accepts a departure from the float32 output only at a near tie
(`thresholds/hunyuanocr-fp8.json`) and checks the printed answers.
