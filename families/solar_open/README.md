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
disabling thinking, KV caches, quantization and parallel
sharding are outside this profile.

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
full-model correctness gate. FP16, FP32, quantized profiles and other checkpoints
are not qualified by this profile.
