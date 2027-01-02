# Solar Open

This family owns `upstage/Solar-Open-100B` at revision
`1f591439b14055004d1a5d1a975608953a022fea`. It exposes `text_generation`
through the native `ITextGeneration` interface.

The profile preserves BF16 checkpoint weights and activations. Normalization
reductions, router logits, sigmoid probabilities, expert weights and routed
expert products and reductions use the
reference implementation's FP32 boundaries. It implements all 48 decoder
layers, grouped-query attention, static YaRN rotary positions, 128 routed
experts with eight selected per token, and one shared expert per layer.

The reference uses Transformers 5.19.0 with eager attention and grouped expert
matrix multiplication. The eight-expert regression checks the FP32 routed sum
before it returns to BF16.

Build with the family requirements installed:

```bash
python -m pip install -r families/solar_open/requirements.txt
python -m tensorrt_model_connect build upstage/Solar-Open-100B \
  --revision 1f591439b14055004d1a5d1a975608953a022fea \
  --precision bf16 --max-sequence-length 72 --output solar.bundle
trtmc run solar.bundle --runtime-root build --prompt Hello \
  --max-new-tokens 2 --temperature 0 --use-chat-template false
```

One request accepts 1–64 prompt tokens and 1–8 generated tokens. Generation
is greedy; native EOS defaults are the published IDs 2, 24 and 25. An explicit
EOS override can select one of those IDs. Raw text uses the original byte BPE
without normalization or an added BOS. Chat formatting supports one user
message and an optional system message, with the upstream template's
`default_system_prompt=False` setting. This avoids injecting its date-dependent
provider message. The template retains its default high reasoning effort. Tool calls, sampling,
disabling thinking, KV caches and parallel sharding are outside this profile.
FP8 weight-only routed experts are available with `--quantization fp8` (see
below).

The bundle contains an embedding plan, 48 decoder plans, a final normalization
and language-head plan, and its tokenizer. The native pipeline reads and loads
one plan at a time and recomputes the full prefix for each output token. This
bounds device memory independently of total checkpoint size. Plan loading and
storage bandwidth can dominate latency; provide enough local storage for the
checkpoint, staged plans and final bundle. Python is used for building and the
test oracle; native generation executes all tensor arithmetic through TensorRT.

The family tests compare raw BF16 attention/decoder/head outputs, exact selected
expert IDs, FP32 routing, multilingual frontend behavior, and exact generated
token IDs and decoded text against Transformers 5.19.0. The full checkpoint test
also covers repeated requests, invalid-request recovery and CLI output:

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/solar_open/tests --e2e-model solar_open -q
```

Set `TRTMC_SOLAR_OPEN_MODEL_DIR` to the pinned local checkpoint,
`TRTMC_RUNTIME_ROOT` to the runtime library directory, and `TRTMC_BINARY` to
the `trtmc` executable. Set `TRTMC_NATIVE_BUILD_DIR` to the CMake build tree
configured with `-DTRTMC_BUILD_TESTS=ON`. The test builds
`solar_open_tokenizer` and `solar_open_e2e` in that tree.
The original reference uses Accelerate CPU offload when the
complete BF16 checkpoint exceeds device memory. Exact token equality is the
full-model correctness gate for BF16 builds. FP16, FP32, other quantized profiles
and other checkpoints are not qualified by this profile.

## FP8 quantization

`--quantization fp8` (BF16 builds; the default stays `none`) quantizes the
original checkpoint while the decoder plans are built (`quantization.py`); FP8
weights and scales are never stored outside the bundle.

| Part | Precision |
|---|---|
| gate, up and down projections of the 128 routed experts in all 48 layers (about 94% of the weights) | FP8 e4m3 weights, one scale `amax / 448` per expert and projection, computed from the BF16 weights at build time; BF16 activations (W8A16, no calibration data) |
| attention, shared expert, router, embedding, `lm_head`, norms | BF16, unchanged |

No ModelOpt or publisher FP8 checkpoint exists for this model; the public
community exports use dynamic or per-channel formats. TensorRT folds a
Dequantize of constants into a 16-bit constant and refuses a Gather on FP8
constants, so each expert stack is dequantized with a run-time scale of 1
before the per-token Gather, and each selected expert's matmul output is
multiplied by its scale. A per-expert Dequantize scale gives non-finite output
on TensorRT 11.5 and is not used. The decoder plans keep the experts at 8 bits:

| GPU | Bundle BF16 / FP8 | 2-token request BF16 / FP8 |
|---|---|---|
| B200 | 191.3 / 101.3 GiB | 418 / 308 s (1.36x) |
| B300 | 191.3 / 101.3 GiB | 385 / 209 s (1.84x) |

TensorRT 11.5.0.63, prompt `Hello`, two greedy tokens, mean of two requests
(every token reloads all 50 plans, so the time follows the bundle size and the
local storage throughput).

Quality, teacher-forced on 32 wikitext-2 test windows of 64 tokens against
Transformers 5.19.0 BF16:

| GPU | Mean KL | Top-1 agreement | Perplexity (Transformers 6.414) | Non-finite |
|---|---|---|---|---|
| B200 | 0.0223 | 96.0% | 6.473 | 0 |
| B300 | 0.0224 | 96.0% | 6.475 | 0 |

The BF16 engine gives a KL of 0.0028, 98.3% top-1 agreement and perplexity
6.409 on the same windows (B300).

The FP8 end-to-end case (`solar-open-100b-fp8`) allows the native greedy tokens
to leave the BF16 reference only at a near tie and checks the teacher-forced KL
of the bundle on a fixed text (`tests/thresholds/solar-open-100b-fp8.json`).
