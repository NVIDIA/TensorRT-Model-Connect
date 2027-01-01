# GLM-4.5V

This family owns `zai-org/GLM-4.5V` at revision
`ed47433b37111465ec527affaaddceff371bca04` and exposes the native
`IVisionLanguageGeneration` Task. It implements the 24-layer image encoder,
46-layer language model, first dense FFN, and 45 MoE layers with 128 routed
experts, eight selected experts and one shared expert per layer.

The profile preserves BF16 checkpoint weights and activations together with the
original FP32 normalization, routing, probability, routed-expert reduction and
vision-rotary boundaries. The reference uses Transformers 5.19.0 with eager
attention and grouped expert matrix multiplication. An eight-expert regression
checks the FP32 routed sum before it returns to BF16.
Image convolutions round to BF16 before adding bias; biased linear projections
retain their fused accumulator bias. A regression checks both boundaries.
One request takes one 224x224 RGB image. The combined image, prompt and output
must fit 128 tokens, including 64 image placeholders. Pass an explicit output
length of 1–8 tokens. Generation is greedy with repetition penalty one.

```bash
python -m pip install -r families/glm4v_moe/requirements.txt
python -m tensorrt_model_connect build zai-org/GLM-4.5V \
  --revision ed47433b37111465ec527affaaddceff371bca04 \
  --precision bf16 --max-sequence-length 128 \
  --image-height 224 --image-width 224 --output glm.bundle
trtmc run glm.bundle --runtime-root build --image image-224.png \
  --prompt 'Describe this image.' --max-new-tokens 8 --temperature 0 \
  --use-chat-template true --enable-thinking false
```

Chat supports one user message, an optional system message and the published
thinking controls. Raw requests insert the image prefix before the supplied
text. Native EOS defaults are 151329, 151336 and 151338; an override can select
one of these IDs. The tokenizer retains byte BPE, added tokens and decoded UTF-8
behavior. Video, sampling, KV caches, adapters and parallel sharding are
outside this profile. FP8 is described under Quantization below.

The bundle contains 49 plans: vision, multimodal embedding, one per decoder
layer and the final normalization and language head. The native pipeline reads
and loads one plan at a time, then recomputes the prefix for each output token.
This bounds device memory independently of total checkpoint size. Within each
MoE layer, the graph computes expert activations with the packed expert weights
and gathers the selected outputs for each token. Plan loading
and storage bandwidth can dominate latency. The builder limits tactic workspace
to 4 GiB; provision local storage for the checkpoint, staged plans and bundle.
All tensor arithmetic executes through TensorRT.

The reference is Transformers 5.19.0 with eager attention and BF16 parameters.
The tests compare native preprocessing, multilingual tokenization, raw and chat
positions, vision-stage outputs, dense and MoE decoder outputs, exact expert
selection, FP32 routing, and exact generated tokens and text. Full validation
also covers repeated requests, invalid-request recovery and CLI output.
The full-checkpoint vision comparison bounds individual feature errors with
absolute tolerance `0.125` and relative tolerance `0.015625`. Different BF16
convolution lowerings produce sparse larger errors that propagate through the
vision blocks. A 4% relative RMS limit also bounds error across the tensor.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/glm4v_moe/tests --e2e-model glm4v_moe -q
```

Set `TRTMC_GLM4V_MOE_MODEL_DIR` to the pinned checkpoint,
`TRTMC_RUNTIME_ROOT` to the native build directory and `TRTMC_BINARY` to its
`trtmc` executable. The original full-checkpoint reference uses Accelerate CPU
offload when needed. Other geometries, precisions and checkpoints require
separate qualification.

## Quantization

`quantization="fp8"` quantizes the language model of the original BF16 checkpoint at
build time. The default stays unquantized BF16.

```bash
python -m tensorrt_model_connect build zai-org/GLM-4.5V \
  --revision ed47433b37111465ec527affaaddceff371bca04 \
  --precision bf16 --quantization fp8 --max-sequence-length 128 \
  --image-height 224 --image-width 224 --output glm-fp8.bundle
```

Recipe (W8A8, static per-tensor scales):

- `zai-org/GLM-4.5V-FP8` uses dynamic per-token activation scales, which a TensorRT plan
  cannot use. Only its list of quantized layers is followed, and the weights are
  quantized from the BF16 checkpoint.
- Quantized in all 46 decoder layers: q/k/v and the attention output, the dense MLP of
  layer 0, the shared expert and the 128 routed experts (gate/up and down). Weight scale
  `max(abs(w)) / 448` per projection; the routed experts of a layer share one scale per
  projection. A per-expert scale makes TensorRT dequantize the expert weights and run BF16
  GEMMs.
- Activation scales `amax / 448` were calibrated once with `calibrate_fp8_scales.py` and
  are stored in `fp8_activation_scales.json`. Calibration ran the BF16 model in
  Transformers over 256 COCO images (224x224), each with a short question and a code, math
  or STEM answer from Nemotron-Post-Training-Dataset-v1, cut to the 128-token profile.
  A down input above 20 times the median stays BF16: the shared-expert down projections of
  layers 2, 43 and 45 and the routed down projections of layers 43 and 45.
- Not quantized: the vision encoder and merger, the embedding, the routers, the norms and
  `lm_head`.
- The plan inspector shows every quantized projection as an FP8 GEMM, including the
  routed experts (`[128, 4096, 2816]` and `[128, 1408, 4096]` FP8 constants).

Results against the default BF16 build with TensorRT 11.5, one 224x224 image and the
native runtime (`trtmc run`). Each output token reloads all 49 plans, so latency follows
the plan bytes read from local storage:

| GPU | Time per output token BF16 / FP8 | FP8 vs BF16 | Bundle BF16 / FP8 |
|---|---|---|---|
| B200 | 214.7 / 79.9 s | 2.7x | 200.7 / 103.8 GiB |
| B300 | 281.0 / 98.0 s | 2.9x | 200.7 / 103.8 GiB |

Teacher-forced against Transformers BF16 (48 held-out COCO images, each with one of six
questions, up to 32 generated tokens, 1,415 steps), no non-finite value:

| Engine | KL mean | Top-1 |
|---|---|---|
| BF16 (default), B200 | 0.0027 | 98.6 % |
| FP8, B200 | 0.0074 | 96.8 % |
| FP8, B300 | 0.0061 | 97.5 % |

The FP8 E2E case checks the first native token against Transformers and bounds the
teacher-forced KL at 0.0075 and top-1 at 0.92 over three image prompts with 32 tokens each
(FP8: KL 0.0051 and top-1 99.0 % on B200, KL 0.0055 and top-1 96.9 % on B300).

NVFP4 is not added: NVFP4 weights alone (block 16, BF16 activations, a lower bound for the
NVFP4 loss) give KL 0.032 and 93.1 % top-1, 4.3 times the FP8 KL.
