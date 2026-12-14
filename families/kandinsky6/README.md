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
