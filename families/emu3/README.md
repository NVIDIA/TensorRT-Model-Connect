# Emu3 image-conditioned chat

This family owns `BAAI/Emu3-Chat-hf` at revision
`414c0a163edad789827ee473a71b75c7de546347`. It implements the
`images_text_to_text` Task using TensorRT engines for the image VQ encoder
(FP32) and the causal language decoder (bf16 by default, FP32 with
`--precision fp32`).

The bundle accepts one 512 × 512 RGB image and a single user prompt. Native
pixels are interleaved float32 values in [0, 1] or UInt8 RGB. Pass one user
message with one image and one text part to the public C11 or C++17 SDK.
Rebuild older `vision_language_generation` bundles for the new primary Task. The published processor's
normalization, four-frame image repetition, spatial encoder, causal temporal
encoder, nearest-code quantization, image-to-text vocabulary map and row-end
tokens are retained. At this image size the processor's resize is an identity.
The native tokenizer implements the published GPT-2 byte-level BPE and one-turn
chat template, preserving Unicode and special-token behavior.

The fixed sequence capacity is 4,480 tokens, including 4,160 image placeholders,
chat framing, prompt and up to 128 new tokens. Generation is greedy, with the
published EOS token. The native decoder recomputes the causal prefix; it does
not retain a KV cache. Unsupported sampling, multiple images, image generation,
video, distributed execution, quantization and profile overrides are rejected.
See Precision below.

```bash
python -m tensorrt_model_connect build /path/to/Emu3-Chat-hf -o emu3.bundle --family emu3 \
  --task images_text_to_text --precision bf16 \
  --max-sequence-length 4480 --image-height 512 --image-width 512
trtmc run emu3.bundle --image image.png --prompt 'Describe this image.' \
  --max-new-tokens 8 --runtime-root /path/to/runtime
```

Tests compare native prompt tokens, Unicode decoding and image normalization to
the published processor; small spatial, temporal, VQ and decoder stages to the
original model; every full-checkpoint image code to the reference; and native
Task and CLI generated tokens and text exactly for the FP32 bundle. The bf16
case (`manifests/emu3-chat-hf-bf16.json`) keeps the exact image codes and instead
requires every native token to be within 1.0 of the FP32 model's largest logit
given the bundle's own earlier tokens and a teacher-forced KL divergence below
0.002 on the FP32 greedy tokens. Repeated requests and recovery after invalid
requests exercise the native lifecycle.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python3 -m pytest \
  families/emu3/tests --e2e-model emu3 -q
```

The benchmark fixture `tests/data/checker.png` reproduces the synthetic checkerboard from the existing checkpoint test.

## Precision

The default build runs the causal text decoder in bf16. The RMS statistics, the
language-model head (one row) and every engine input and output stay FP32, and
the image VQ encoder stays FP32 so its nearest-code search keeps the published
image codes; the runtime and `runtime.json` are the same for both precisions.
The bf16 decoder uses the TensorRT attention layer with its causal mask:
TensorRT 11.5 cannot build the explicit FP32-masked Softmax over 1024 or more
bf16 rows. The FP32 build (`--precision fp32`) keeps the explicit FP32
attention. The text engine has no KV cache: every generated token runs all 4480
rows.

TensorRT 11.5, 4480-token profile, GPU time; a request is the vision engine
plus 8 text steps:

| GPU | Text step FP32 / bf16 | Request FP32 / bf16 | Text plan FP32 / bf16 |
|---|---|---|---|
| B200 | 1606 / 59.1 ms (27.2x) | 12.91 / 0.536 s (24.1x) | 31.7 / 17.2 GiB |
| B300 | 1306 / 53.6 ms (24.4x) | 10.51 / 0.489 s (21.5x) | 31.7 / 17.2 GiB |

The FP32 vision engine takes 63.0 ms (B200) / 60.7 ms (B300) in both builds.
Against the FP32 Transformers model on 24 held-out COCO image requests (up to 24
greedy tokens each, teacher forced, 415 positions), the bf16 build has a mean
KL divergence of 1.6e-4 (B200) / 1.5e-4 (B300) and 99.5% / 99.3% top-1
agreement; the first 16 free-running greedy tokens equal the FP32 model's in
23 / 24 (B200) and 22 / 24 (B300) requests; no logit is non-finite. In the bf16
E2E case the largest greedy logit gap is 0.003 and the teacher-forced KL
3.5e-5 (B200) / 3.0e-5 (B300).
