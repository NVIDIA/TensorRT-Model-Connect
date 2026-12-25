# Kandinsky 6 (`kandinsky6`)

Self-contained TensorRT family for `Kandinsky6TI2VAPipeline` checkpoints such as
[`kandinskylab/Kandinsky-6.0-Lite-distill-5s-Diffusers`](https://huggingface.co/kandinskylab/Kandinsky-6.0-Lite-distill-5s-Diffusers).

## Supported Tasks and Profile

- Semantic tasks: `text_to_audio_video` (default) and `initial_image_text_to_audio_video`
- Precision: `bf16` (mixed BF16/FP32 strongly typed TensorRT graphs with FP32 `CLIPTextModel` pooled text encoder, time/AdaLN modulation, normalization, rotary embeddings, attention reductions, 3D video VAE, MMAudio mel VAE, and BigVGAN vocoder)
- Bundle build and inspection CLI: `trtmc build` and `trtmc inspect <bundle>`; runtime execution through the public C11 (`trtmc_c`) and C++17 (`trtmc::TextToAudioVideo`, `trtmc::InitialImageTextToAudioVideo`) SDKs
- Bundle trust boundary: serialized TensorRT `.plan` sections contain executable GPU code; follow the [Model Connect trust boundary](https://nvidia.github.io/TensorRT-Model-Connect/getting-started/project-overview/#trust-boundary) and [TensorRT security guidance](https://docs.nvidia.com/deeplearning/tensorrt/latest/reference/security.html), loading only bundles built locally or verified from a trusted source.

## Components

- `text_encoder/` + `tokenizer/`: Qwen2.5-VL language encoder (`Qwen2_5_VLForConditionalGeneration` text branch)
- `text_encoder_2/` + `tokenizer_2/`: CLIP pooled text encoder (`CLIPTextModel`)
- `transformer/`: joint multimodal video/audio diffusion transformer (`Kandinsky6Transformer3DModel`) with `PiflowScheduler`
- `vae/`: 3D causal video VAE (`AutoencoderKLHunyuanVideo`) for first-frame conditioning and temporal-tiled decoding
- `audio_vae/` + `vocoder/`: `MMAudioVAE` and `MMAudioVocoder` producing synchronized 44.1 kHz mono audio

Test fixture origins and licenses are recorded in the repository root `ASSET_LICENSES.md`, and upstream attributions are recorded in `NOTICE`.

## FP8 Quantization Study (Not Shipped)

Only `quantization=none` is offered. A self-quantized FP8 diffusion
transformer was built and measured with TensorRT 11.5 and is not shipped:
the request is not faster and the video changes visibly. No FP8 or NVFP4
export of this checkpoint is published.

Recipe measured: in the 32 visual blocks, the video self-attention q/k/v,
the video cross-attention q, the video-to-audio cross-attention q, the
audio-to-video cross-attention k/v and the video feed-forward up and down
projections as FP8 (e4m3) GEMMs (288 GEMMs), per-tensor weight scale
amax / 448, static per-tensor activation scales from max calibration
(16 video and audio prompts, all 10 steps, 480x864x121 and 288x512x25).
Attention output projections (after the fused attention), the audio
stream, text encoders, VAEs and vocoder stayed BF16.

Speed, one request, 10 steps, native runtime:

| GPU, profile | BF16 request | FP8 request | FP8 + NVFP4 feed-forward | Bundle BF16 / FP8 / NVFP4 |
|---|---|---|---|---|
| B300, 480x864x121 | 82.6 s | 82.1 s (1.01x) | 80.4 s (1.03x) | 23.2 / 21.9 / 21.6 GiB |
| B200, 288x512x25 | 20.4 s | 19.9 s (1.03x) | not built | 23.2 / 21.9 GiB |

The diffusion transformer is only a small part of a request (on B200 at
480x864x121 about 13 s of 76 s; FP8 makes it about 1.24x faster); the
FP32 video VAE decoder and plan loading take most of the time.

Quality, 6 held-out prompts, the same seeds for Diffusers and all builds:

| Build | LPIPS / PSNR vs Diffusers, B200, 288x512x25 | LPIPS / PSNR vs Diffusers, B300, 480x864x121 |
|---|---|---|
| BF16 (default) | 0.028 / 34.0 dB | 0.085 / 27.7 dB |
| FP8 | 0.101 / 26.8 dB | 0.180 / 24.0 dB |
| FP8 + NVFP4 feed-forward | not built | 0.249 / 21.0 dB |

FP8 LPIPS is 2 to 3.6 times the BF16 floor (one prompt 0.33 at
480x864x121). Smaller FP8 sets do not stay near the floor either (LPIPS
against the BF16 build at 288x512x25: all 288 GEMMs 0.087, feed-forward
up and down only 0.048, feed-forward up only 0.064, attention projections
only 0.052). With the feed-forward in NVFP4 the audio is lost (audio SNR
against the BF16 build -0.4 dB, FP8 7.4 dB).
