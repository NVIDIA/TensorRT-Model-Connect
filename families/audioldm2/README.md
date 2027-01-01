# AudioLDM2

Builds `cvssp/audioldm2` as a family-owned TensorRT text-to-audio pipeline in
fp16 (default) or FP32.
The family owns CLAP and T5 text encoding, dual projection, continuous GPT-2
conditioning, the three-context diffusion UNet, deterministic DDIM updates,
spectrogram VAE decoding, HiFi-GAN synthesis, and native tokenization.

The profile produces one 2.56-second mono waveform at 16 kHz (40960 samples).
Both tokenizers accept at most 64 tokens. The negative T5 prompt is truncated to
the positive prompt's length, following the published pipeline. Eight continuous
GPT-2 vectors condition the UNet. Generation supports 1–8 DDIM steps and guidance
from one through twenty; defaults are two steps and guidance 3.5. The native
pipeline preserves the scheduler's offset, final alpha, absolute GPT-2 positions,
and the published crop of the vocoder's 40992-sample output.

```bash
python -m tensorrt_model_connect build CHECKPOINT -o audioldm2.bundle \
  --family audioldm2 --task audio_diffusion_generation --precision fp16 \
  --max-sequence-length 64
trtmc generate-audio-diffusion audioldm2.bundle --prompt 'A dog is barking.' \
  --num-steps 2 --guidance-scale 3.5 --duration-seconds 2.56 \
  --seed 437 --output audio.wav
```

## Precision

The default fp16 build runs CLAP, the dual projection, GPT-2, the UNet, the VAE
and HiFi-GAN in fp16 and the T5 encoder in bf16, because FP16 overflows in its
feed-forward layers. The DDIM update and the UNet timestep features stay FP32,
and every engine keeps FP32 inputs and outputs, so the native runtime is the
same for both precisions. `--precision fp32` builds the previous FP32 engines.

TensorRT 11.5, GPU time of one default request (two DDIM steps, guidance 3.5;
sum of engine times):

| GPU | FP32 | fp16 | Speedup |
|---|---|---|---|
| B200 | 91.1 ms | 14.0 ms | 6.5x |
| B300 | 87.5 ms | 15.0 ms | 5.8x |

The bundle shrinks from 3.96 to 1.86 GiB. The fp16 waveform is not
sample-identical to the FP32 pipeline: two DDIM steps with guidance amplify
16-bit rounding. On 16 held-out requests (12 prompts with two steps, 4 with
eight steps) the fp16 build stays in the range of the Diffusers fp16 pipeline,
both measured against the FP32 reference with the FP64 UNet:

| Output | Log-spectral distance, mean / max | Min SNR |
|---|---|---|
| fp16 build, B200 | 1.70 / 3.81 dB | 7.6 dB |
| fp16 build, B300 | 1.57 / 3.57 dB | 12.5 dB |
| Diffusers fp16 pipeline | 1.26 / 4.14 dB | 7.6 dB |
| FP32 build | 0.002 / 0.007 dB | 75.0 dB |
| Same prompt, other seed (scale) | 22.0 / 29.5 dB | -5.7 dB |

## FP8 quantization study (not shipped)

No FP8 or NVFP4 checkpoint of AudioLDM2 exists on the Hub, so FP8 was measured
by quantizing the published UNet at build time on top of the fp16 build. Recipe
(public ModelOpt recipe for diffusion UNets): every Conv2d and Linear layer of
the UNet (530 layers) except `conv_in`, `conv_out`, `conv_shortcut`, the time
embedding and the attention output projections; per-tensor weight scales
`amax / 448`; static activation scales `amax / 448` calibrated during the build
on 24 fixed requests (2, 4 and 8 DDIM steps); fp16 Dequantize. The text
encoders, GPT-2, the VAE and HiFi-GAN stay 16-bit. The engine inspector shows
388 fused kernels with FP8 activations and FP8 weights; the UNet plan shrinks
from 670 to 382 MiB.

TensorRT 11.5, same 16 held-out requests and reference as the fp16 table
(log-spectral distance mean / max, min SNR; GPU time of one default request):

| Build | B200 request | B300 request | Bundle | B200 quality | B300 quality |
|---|---|---|---|---|---|
| fp16 (default) | 14.0 ms | 15.0 ms | 1.86 GiB | 1.70 / 3.81 dB, 7.6 dB | 1.57 / 3.57 dB, 12.5 dB |
| FP8 UNet, 530 layers | 13.8 ms (1.01x) | 16.2 ms (0.93x) | 1.58 GiB | 7.62 / 9.59 dB, -2.2 dB | 7.56 / 9.33 dB, -1.8 dB |
| FP8 UNet feed-forward only, 96 layers | 14.4 ms (0.97x) | 15.8 ms (0.95x) | 1.75 GiB | 5.26 / 6.10 dB, 0.6 dB | 5.13 / 5.72 dB, 1.5 dB |

Why it is not shipped:

- No speed gain. The UNet runs on a 64x16 latent with batch 2, so its GEMMs and
  convolutions are small; the UNet call goes from 3.97 to 3.89 ms on B200 and
  from 4.71 to 5.31 ms on B300.
- Quality. One FP8 UNet call is 2% to 3% (relative L2) away from the FP32 UNet,
  the same as a PyTorch simulation with the same scales, so the loss comes from
  the 8-bit format, not from TensorRT. Two guided DDIM steps amplify it: the
  waveforms are about 4.5 times further from the reference than the fp16
  build (3 times with the feed-forward layers only). No output was non-finite.
  Weight-only FP8 (FP8 weights, fp16 activations) was checked in the same
  simulation: 1.5% per UNet call (0.7% for the feed-forward layers only),
  still 5 to 11 times the 0.13% of the fp16 engine, so it was not built.
- NVFP4 was not measured: FP8 already fails on quality, NVFP4 is lossier, and
  TensorRT has no FP4 convolution.

For local E2E validation, install the family dependencies, stage the pinned
checkpoint in the Hub cache, and build the native CLI and consumers.

```sh
python -m pip install -r families/audioldm2/requirements.txt pytest
cmake -S . -B build -DTRTMC_BUILD_TESTS=ON -DTRTMC_BUILD_FAMILIES=audioldm2 \
  -DTRTMC_ENABLE_BYOK=OFF
cmake --build build --target trtmc trtmc_backend_trt trtmc_model_audioldm2 \
  audioldm2_e2e audioldm2_tokenizer
TRTMC_RUNTIME_ROOT="$PWD/build" TRTMC_NATIVE_BUILD_DIR="$PWD/build" \
  TRTMC_BINARY="$PWD/build/trtmc" PYTHONPATH=core/builder:apps/benchmark:. \
  python -m pytest families/audioldm2/tests --e2e-model audioldm2 -q
```

A nonnegative seed reproduces native Gaussian latent generation. Seed minus one
uses fresh entropy. To replay identical inputs across implementations, supply
8192 finite float32 values in `[1,8,64,16]` layout with `--initial-latents-raw`.
The public `IAudioDiffusionGeneration` Task accepts the same controls.

The manifest pins the checkpoint and reference package versions. Small-model
comparisons cover text embeddings and layers, projection, continuous decoding,
UNet blocks, VAE blocks, vocoder output, and DDIM updates at 5e-5 absolute and
relative tolerance for FP32 and at 2% relative error for the fp16 build. The FP32
case compares every waveform sample at 0.0002 absolute and relative tolerance;
the fp16 case bounds the log-spectral distance and the SNR of every waveform
against the same reference. Both cases check exact native repeats,
negative prompts, UTF-8 input, invalid request recovery, seeded generation,
and float32 WAV output. The pinned Diffusers reference evaluates the UNet in
FP64 because the first DDIM update amplifies FP32 rounding differences across
GPUs. The UNet noise prediction is cast back to FP32 before DDIM. The rest of
the pipeline uses FP32. The Transformers v5 reference adapter restores
GPT2Model's generic generation bookkeeping callback.

Native compilation requires ICU and SentencePiece. Quantization, sharding,
variable audio duration, transcription conditioning, waveform ranking, and KV
caching are outside this profile.
