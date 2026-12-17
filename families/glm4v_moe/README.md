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
behavior. Video, sampling, KV caches, adapters, quantization and parallel
sharding are outside this profile.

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
