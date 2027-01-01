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
