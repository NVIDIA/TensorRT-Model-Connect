# HunyuanDiT Distilled

This family implements the [Tencent-Hunyuan/HunyuanDiT-v1.1-Diffusers-Distilled](https://huggingface.co/Tencent-Hunyuan/HunyuanDiT-v1.1-Diffusers-Distilled) checkpoint for the `text_to_image` Task. The TensorRT bundle targets one 1024×1024 RGB image per request in BF16 on one device. The checkpoint retains its upstream license.

The family builds the BERT and multilingual T5 prompt encoders, DiT velocity predictor, and VAE decoder. Generation uses the checkpoint's 25-step DDPM profile by default. The optional initial-latent replay is a contiguous float32 `[1, 4, 128, 128]` tensor. Both ordinary and replay generation use the configured seed for stochastic DDPM steps.

The native WordPiece tokenizer uses ICU for Unicode normalization. Each UTF-8 prompt is limited to 64 KiB before tokenization.
