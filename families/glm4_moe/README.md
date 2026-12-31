# GLM-4 MoE

The `glm4_moe` family runs `Glm4MoeForCausalLM` checkpoints through the
`text_continuation` Task. The initial checkpoint is
[zai-org/GLM-4.5-Air](https://huggingface.co/zai-org/GLM-4.5-Air).
It uses native BF16 weights on one GPU with one sequence per request,
host-side token embedding lookup (`embed_tokens.bin`), per-layer TensorRT
engines (`layer.<n>.plan`) with in-place fixed-capacity KV caches, and a
final norm and LM-head engine (`head.plan`). Multi-token prediction (MTP)
layers outside the causal-LM path are ignored during build.

The Task accepts a raw text prefix or token IDs. For chat prompts, apply the
checkpoint's chat template before calling the Task. Set the build's
`max_sequence_length` to cover prompt plus generation length (the manifest
uses 2,048 tokens). Sampling follows the shared sampling guide over the full
model vocabulary: `temperature <= 0`, `top_p <= 0`, or default sampling
parameters (`top_k=1`, `top_p=1`, `min_p=0`) select greedy decoding; when
`top_k <= 1` and `0 < top_p < 1` (or `min_p > 0`), nucleus/min-p filtering uses
the full model vocabulary.

TensorRT engine plan sections inside a bundle are executable artifacts; load
only locally built or trusted bundles through the CLI and C/C++ SDK. See
`families/glm4_moe/NOTICE` for third-party notices.

The pinned E2E cases compare greedy token IDs and decoded text against the
BF16 Transformers reference through both the CLI and the C/C++ SDK. Run them
with the `glm4_moe` runtime plugin and the pinned checkpoint in the local
Hugging Face cache:

```sh
pytest families/glm4_moe/tests/test_e2e.py \
  --e2e-testcase glm-4.5-air-english,glm-4.5-air-chinese
```

## Quantization

`quantization="fp8"` quantizes the decoder of the original BF16 checkpoint at build time.
The default stays unquantized BF16.

```bash
python -m tensorrt_model_connect build zai-org/GLM-4.5-Air \
  --revision a24ceef6ce4f3536971efe9b778bdaa1bab18daa \
  --precision bf16 --quantization fp8 --max-sequence-length 2048 \
  --output glm-4.5-air-fp8.bundle
```

Recipe (W8A8, static per-tensor scales):

- `zai-org/GLM-4.5-Air-FP8` uses dynamic per-token activation scales, which a TensorRT plan
  cannot use. Only its list of quantized layers is followed, and the weights are quantized
  from the BF16 checkpoint.
- Quantized in all 46 decoder layers: q/k/v and the attention output, the dense MLP of
  layer 0, the shared expert and the 128 routed experts (gate/up and down). Weight scale
  `max(abs(w)) / 448` per projection; the routed experts of a layer share one scale per
  projection.
- Activation scales `amax / 448` were calibrated once with `calibrate_fp8_scales.py` and
  are stored in `fp8_activation_scales.json`. Calibration ran the BF16 model in
  Transformers over 512 cnn_dailymail training articles with their highlights in the chat
  template. A down input above 20 times the median of its kind would stay BF16; none does
  for this checkpoint.
- Not quantized: the embedding, the routers, the norms and `lm_head`.
- The plan inspector shows every quantized projection as an FP8 GEMM, including the
  selected routed experts.

Results with TensorRT 11.5 and the native runtime (`trtmc run`, a prompt of about 100
tokens, 128 greedy tokens, mean of 2 runs):

| GPU | Decode per token BF16 / FP8 | Prefill BF16 / FP8 | Bundle BF16 / FP8 |
|---|---|---|---|
| B200 | does not fit / 17.0 ms | does not fit / 1.11 s | 202.0 / 102.0 GiB |
| B300 | 38.2 / 16.8 ms (2.3x) | 2.40 / 1.14 s | 202.0 / 102.0 GiB |

The BF16 plans (202 GiB with the KV caches) do not fit the 178 GiB of one B200, so the
default build cannot run there; the FP8 build can.

Teacher-forced against Transformers BF16 (24 chat prompts in English, Chinese and code,
48 generated tokens each, 1,152 steps), no non-finite value:

| Engine | KL mean | Top-1 |
|---|---|---|
| BF16 (default), B300 | 0.0011 | 98.6 % |
| FP8, B200 | 0.0043 | 97.9 % |
| FP8, B300 | 0.0041 | 98.4 % |

The FP8 E2E case checks the native answer and bounds the teacher-forced KL at 0.008 and
top-1 at 0.94 over three chat prompts with 32 tokens each. Repeated FP8 runs on B200 and
B300 gave KL 0.003 to 0.005 and top-1 97.9 to 100 %; activation scales multiplied by 0.3
give KL 0.053 and fail. The Transformers reference keeps the decoder layers that do not fit
on the GPU in CPU memory and copies their weights to the GPU for each call, so the case also
runs on B200 (without Accelerate).

NVFP4 is not added: NVFP4 weights alone (block 16, BF16 activations, a lower bound for the
NVFP4 loss) give KL 0.016 and 96.3 % top-1, 5.0 times the KL of FP8 weights alone (0.0033)
and about 4 times the KL of the FP8 engine.
