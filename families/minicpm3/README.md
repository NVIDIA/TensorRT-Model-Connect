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
