# MiniCPM3-4B text generation

The supported checkpoint is `openbmb/MiniCPM3-4B` at revision
`d6b14ddaefdb11c624dd75c3c779549bc90b08cb`. The native profile supports
single-request fp16 (default) or FP32 TensorRT greedy generation for raw
prompts (see "Precision").

In a TensorRT and CUDA environment with Model Connect installed, run

```sh
hf download openbmb/MiniCPM3-4B --revision d6b14ddaefdb11c624dd75c3c779549bc90b08cb --local-dir minicpm3-4b
trtmc build minicpm3-4b -o minicpm3-4b.bundle --family minicpm3 \
  --task text_generation --precision fp16 --max-sequence-length 128
trtmc run minicpm3-4b.bundle --prompt "The capital of France is" --max-new-tokens 16
```

The checkpoint's Python reference uses Transformers 4.41.2. Prepare the
isolated reference with the repository pipeline setup step and
`MODEL=minicpm3` before selecting the family E2E test. Cache the pinned Hub
snapshot first. The E2E test trusts the contents of that local Hub cache.
The isolated reference stages allowlisted files with size bounds before
parsing metadata or loading code. It compares any `TRTMC_MINICPM3_MODEL_DIR`
override against the cached snapshot byte for byte. The cache contents
must come from the pinned Hub revision for the parity result to apply.
Both the reference and native builder use the private staged copy.

## Precision

`--precision fp16` (the default) stores the projection, embedding and language
head weights in fp16 and runs their GEMMs in fp16; the residual stream, norms,
attention and the float32 cache stay float32. `--precision fp32` keeps the whole
decoder in float32 (TF32 off) and reproduces the reference tokens exactly. The
fp16 E2E case feeds the float32 reference tokens one at a time and bounds the mean
KL divergence of the decoder logits from the reference logits and their top-1
agreement. Measured with TensorRT 11.5 (default 256-token cache; decoder step
without host copies, and a native request of an 8-word prompt and 64 new tokens):

| Build | Decoder plan | Step B200 | Step B300 | Request B200 | Request B300 | Teacher-forced KL / top-1 (B200, B300) |
|---|---|---|---|---|---|---|
| fp32 | 15.2 GiB | 6.2 ms | 6.0 ms | 11.1 s | 16.1 s | 0 / 100% |
| fp16 | 7.6 GiB | 5.1 ms | 4.4 ms | 11.2 s | 15.2 s | 1.1e-5 / 100%, 2.5e-5 / 100% |

KL and top-1 cover 1,024 tokens of 8 held-out STEM conversations. Each native step
copies the whole float32 cache between host and device, which bounds the request
time of every precision.

## FP8 quantization

`--quantization fp8` (with `--precision fp16`) self-quantizes the original BF16
checkpoint while the engine is built; FP8 weights are never stored. No ModelOpt
FP8 or NVFP4 checkpoint of this model exists. The recipe quantizes the low-rank
attention projections (`q_a`, `q_b`, `kv_a`, `kv_b`, `o`) and the gate, up and
down projections of every layer as W8A8 with per-tensor scales: the weight scale
is `amax / 448` and each input has one static scale from `activation_amax.json`,
calibrated offline by `calibrate_scales.py` in the isolated reference environment
(maximum of the input over 128 code and math conversations of up to 512 tokens,
in float32). The
down projections of layers 14 and 59, whose input maximum is more than 20 times
the median, stay fp16, as do the embedding, the language head, the norms, the
attention core and the cache. The FP8 GEMMs dequantize to float32: a float16
Dequantize gives nonfinite logits for every token on TensorRT 11.5. A checkpoint
without calibrated maxima is rejected.

| Build | Decoder plan | Step B200 | Step B300 | Request B200 | Request B300 | Teacher-forced KL / top-1 |
|---|---|---|---|---|---|---|
| fp16 | 7.6 GiB | 5.1 ms | 4.4 ms | 11.2 s | 15.2 s | 1.1e-5 to 2.5e-5 / 100% |
| FP8, all projections (shipped) | 4.0 GiB | 4.4 ms | 4.2 ms | 11.1 s | 16.2 s | 0.0077 / 97.7% |
| FP8, feed-forward only | 4.8 GiB | - | 4.0 ms | - | - | 0.0074 / 95.3% |
| NVFP4 feed-forward, FP8 attention | 2.8 GiB | - | 5.0 ms | - | - | 0.136 / 86.7% |

The decoder runs one token per step, so the GEMMs are weight-bandwidth bound but
the step is dominated by the many small kernels and the host cache copies:
FP8 mainly halves the plan. NVFP4 is not offered: it is slower than fp16 and its
KL is 17 times the FP8 KL. The FP8 E2E case fails as intended when the activation
scales are multiplied by 0.1 or 0.3.
