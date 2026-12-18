# Hunyuan A13B

This family owns `tencent/Hunyuan-A13B-Instruct` at revision
`290ddb9a56ed23c2c83a1c8081533e58925df952` and exposes native `text_generation`.
The initial profile preserves BF16 checkpoint weights and activations, explicit
FP32 router parameters, FP32 normalization reductions, probability arithmetic and
routed expert products and reductions.
K/V projections retain FP32 accumulation before their BF16 output rounding.
A private unit input keeps those accumulators explicit while checkpoint weights
remain compact; the native pipeline always supplies exactly one.
It implements all 32 layers, Q/K normalization after rotary positions, fixed-alpha
NTK positions, 64 routed experts with eight selected per token, and one shared
expert per layer. The output head shares checkpoint embedding weights.

The eight-expert regression uses grouped matrix multiplication and checks the
FP32 routed sum before it returns to BF16.
The projection regression also checks the FP32 K/V accumulator directly.

```bash
python -m pip install -r families/hunyuan_moe/requirements.txt
python -m tensorrt_model_connect build tencent/Hunyuan-A13B-Instruct \
  --revision 290ddb9a56ed23c2c83a1c8081533e58925df952 \
  --precision bf16 --max-sequence-length 72 --output hunyuan.bundle
trtmc run hunyuan.bundle --runtime-root build \
  --prompt "What is the capital of France? Answer:" \
  --max-new-tokens 2 --temperature 0 --use-chat-template false
```

One request accepts 1–64 prompt tokens and 1–8 new tokens with greedy generation
and repetition penalty one. Native EOS defaults are the published IDs 127960 and
127967; an explicit override can select either ID. The tokenizer preserves the
published `ignore_merges` byte BPE and the reference backend's decoded spacing. Raw text has
no inserted BOS. Chat supports one user turn and an optional nonempty system
message using the original template. Sampling, KV caches, parallel sharding,
quantization and thinking controls are outside this profile.

The family emits an embedding plan, 32 decoder plans and a final normalization
and tied language-head plan. Native inference loads one plan at a time and
recomputes the full prefix per token. Device memory is bounded independently of
total checkpoint size; plan loading and storage bandwidth can dominate latency.
All tensor arithmetic executes through TensorRT. The BF16 build and native
inference were exercised on one 48 GiB NVIDIA DRIVE P2021. The bundle for a
72-token profile occupies about 152 GiB. Local storage also needs room for the
checkpoint and staged plans.

The BF16 generation reference is the built-in `HunYuanMoEV1ForCausalLM` in
Transformers 5.19.0 with eager attention, `batched_mm` experts for both prefill
and decode, and the checkpoint's disabled token-dropping configuration.
The math check asserts BF16 attention, decoder and head outputs, exact selected
expert IDs and FP32 routing. Its intermediate attention-boundary differences
are diagnostic. The native Task checks exact generated token IDs and text for
all manifest requests, including multilingual tokenization, chat formatting,
repeated requests and recovery after invalid requests. The CLI checks the first
raw manifest prompt against the same reference.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/hunyuan_moe/tests --e2e-model hunyuan_moe -q
```

Set `TRTMC_HUNYUAN_MOE_MODEL_DIR` to the pinned checkpoint,
`TRTMC_RUNTIME_ROOT` to the runtime libraries, and `TRTMC_BINARY` to the
`trtmc` executable. Set `TRTMC_NATIVE_BUILD_DIR` to the configured CMake
build directory for the two native test helpers. Local builds that store the
runtime libraries and helpers in the same build directory can use
`TRTMC_RUNTIME_ROOT` for both.
The original reference can use Accelerate CPU offload. The published custom-code
implementation and other library versions are not claimed equivalent by this
profile. Other checkpoints and precisions require separate qualification.
