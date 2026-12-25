# InstructBLIP Flan-T5 XL

This family implements `Salesforce/instructblip-flan-t5-xl` revision
`bf9bd58cb3bb06e88c03b80f9cc346b90094bc6d` through the native
`IVisionLanguageGeneration` Task.

The encoder plan owns the vision transformer, instruction-conditioned
Q-Former, language projection, T5 encoder, and decoder cross-attention keys
and values. The decoder plan owns one greedy token step and its self-attention
caches. The family runtime owns both tokenizers, RGB preprocessing, request
validation, cache reset, EOS handling, and text decoding. Input pixels are
interleaved RGB floats in `[0, 1]`; the family applies the checkpoint's square
224-pixel bicubic resize and CLIP normalization.

The supported profile is BF16 (default) or FP32, one image per request, batch size one, tensor
parallel size one, up to 64 Q-Former instruction tokens, and 128 encoder
positions including 32 image-query positions. The default decoder capacity
is 128 tokens. Quantization, other language-model backbones, and alternate
image framing are outside this profile.

## Precision

The engines build in bf16 by default; `--precision fp32` builds the previous
FP32 engines. In bf16 the weights, GEMMs, attention value products and
activations of the vision transformer, Q-Former and Flan-T5 are bf16. The
residual stream, norms, attention scores, masks and softmax stay fp32, and the
engine inputs, outputs and decoder caches stay fp32, so the runtime and bundle
layout are unchanged. fp16 is refused: the Flan-T5 activations overflow fp16
(all logits non-finite), which is a known T5 property.

48 COCO image and instruction pairs, TensorRT 11.5, Transformers FP32
reference. Request time is one request with 24 generated tokens; step is one
decoder token:

| GPU | Precision | Request | Encoder | Step | Plans (encoder + decoder) |
|---|---|---|---|---|---|
| B200 | FP32 | 76.2 ms | 29.8 ms | 2.62 ms | 9.7 + 5.6 GiB |
| B200 | bf16 | 44.5 ms (1.71x) | 5.75 ms | 2.14 ms | 4.9 + 2.8 GiB |
| B300 | FP32 | 72.6 ms | 28.3 ms | 2.51 ms | 9.7 + 5.6 GiB |
| B300 | bf16 | 41.8 ms (1.74x) | 6.06 ms | 1.96 ms | 4.9 + 2.8 GiB |

Teacher-forced bf16 quality against the reference over 390 answer positions:
mean KL 1.0e-4 (B200) and 1.1e-4 (B300), top-1 agreement 100% and 99.7%,
greedy answers identical for 48/48 and 47/48 pairs, no non-finite values.

Install `requirements.txt` and `tests/requirements.txt`. Transformers 4.52.4
preserves this checkpoint's distinct embedding and output matrices; the
reference uses unmodified upstream models with eager FP32 attention. Build
`trtmc_backend_trt`, `trtmc_model_instructblip`, and `instructblip_e2e`, set `TRTMC_RUNTIME_ROOT` to
the native build directory, and set `TRTMC_INSTRUCTBLIP_MODEL_DIR` to the pinned
local checkpoint.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python3 -m tools.model_ci validate
PYTHONPATH=core/builder:apps/benchmark:. python3 -m pytest \
  families/instructblip/tests --e2e-model instructblip -q
```

The selected E2E compares every small-model encoder boundary, decoder logits,
and cache value at `5e-5` absolute and relative tolerance. The real checkpoint
must produce exactly the upstream token IDs and text for different images
and instructions, from the bf16 default engines and from the FP32 engines. Native tokenization includes Unicode, unknown, special,
and empty inputs; Pillow preprocessing must agree within `2e-6`. Repeated
requests and rejection recovery use the same loaded native Task.
