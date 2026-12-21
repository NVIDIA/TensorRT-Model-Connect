# AudioLDM2

Builds `cvssp/audioldm2` as a family-owned FP32 TensorRT text-to-audio pipeline.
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
  --family audioldm2 --task audio_diffusion_generation --precision fp32 \
  --max-sequence-length 64
trtmc generate-audio-diffusion audioldm2.bundle --prompt 'A dog is barking.' \
  --num-steps 2 --guidance-scale 3.5 --duration-seconds 2.56 \
  --seed 437 --output audio.wav
```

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
relative tolerance. Full-checkpoint validation compares every waveform sample
at 0.0002 absolute and relative tolerance and checks exact native repeats,
negative prompts, UTF-8 input, invalid request recovery, seeded generation,
and float32 WAV output. The pinned Diffusers reference evaluates the UNet in
FP64 because the first DDIM update amplifies FP32 rounding differences across
GPUs. The UNet noise prediction is cast back to FP32 before DDIM. The rest of
the pipeline uses FP32. The Transformers v5 reference adapter restores
GPT2Model's generic generation bookkeeping callback.

Native compilation requires ICU and SentencePiece. Quantization, sharding,
variable audio duration, transcription conditioning, waveform ranking, and KV
caching are outside this profile.
