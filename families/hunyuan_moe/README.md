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
message using the original template. Sampling, KV caches, parallel sharding
and thinking controls are outside this profile; FP8 is described below.

The family emits an embedding plan, 32 decoder plans and a final normalization
and tied language-head plan. Native inference loads one plan at a time and
recomputes the full prefix per token. Device memory is bounded independently of
total checkpoint size; plan loading and storage bandwidth can dominate latency.
All tensor arithmetic executes through TensorRT. The BF16 build and native
inference were exercised on one GPU with 48 GiB of memory. The bundle for a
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

## Quantization

`--quantization fp8` stores the decoder linear weights as FP8 E4M3 with one
per-tensor scale (amax / 448) computed from the BF16 checkpoint at build time.
Nothing derived from the checkpoint is stored in the repository. The layer list
follows the published `tencent/Hunyuan-A13B-Instruct-FP8` checkpoint: Q/K/V/O,
the shared expert and the 64 routed experts per layer. The router, embeddings,
norms and the tied head stay BF16. The 64 routed experts of one projection share
one scale, so the selected experts are gathered from one FP8 table.
Activations stay BF16 (weight-only FP8): TensorRT 11.5 has no FP8 kernel for the
one-row batched expert products, and static activation scales on the dense
projections gave more error for a 1% smaller plan.

```bash
python -m tensorrt_model_connect build tencent/Hunyuan-A13B-Instruct \
  --revision 290ddb9a56ed23c2c83a1c8081533e58925df952 \
  --precision bf16 --quantization fp8 --max-sequence-length 72 --output hunyuan-fp8.bundle
```

TensorRT 11.5, 72-token profile, one raw prompt with 4 new tokens, two runs
(the request time is mostly plan loading; speed compares the faster runs):

| GPU | BF16 bundle | FP8 bundle | BF16 request | FP8 request | FP8 speed |
|---|---|---|---|---|---|
| B200 | 151 GiB | 77 GiB | 433-460 s | 223-226 s | 1.9x |
| B300 | 151 GiB | 76 GiB | 557-586 s | 237-308 s | 2.4x |

Teacher-forced scores against Transformers BF16 over 32 prompts (24 WikiText
passages and 8 chat prompts, 1717 positions with 8 greedy tokens each):

| Bundle | KL mean | top-1 agreement | same 8 greedy tokens |
|---|---|---|---|
| BF16 | 0.051 | 92.3% | 23-25 / 32 |
| FP8 | 0.130 | 87.9% | 24 / 32 |

The extra loss comes from FP8 weight rounding alone: Transformers with the same
FP8 weights and BF16 math gives KL 0.120, and per-expert or per-row scales give
the same weight error. The loss is largest on high-entropy positions of the
WikiText passages; with those FP8 weights the greedy tokens of the 8 chat prompts
do not change (KL 0.0003 on the generated steps). Over the 80 scored positions
of the E2E case (four short prompts and three chat answers) the BF16 bundle gives
KL 0.0027 with 100% top-1 and the FP8 bundle KL 0.033 with 97.5% top-1.
The FP8 E2E case `hunyuan-a13b-fp8` checks the native first tokens and the
teacher-forced top-1 agreement and KL of the bundle plans.
NVFP4 is not supported.
