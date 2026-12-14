# DeepSeek-VL Hybrid

This family implements single-image greedy text generation for
[deepseek-community/deepseek-vl-7b-chat](https://huggingface.co/deepseek-community/deepseek-vl-7b-chat)
through `images_text_to_text`. Build from the three FP16 safetensors shards
with the TensorRT backend. The vision engine fuses the 384-pixel SigLIP and
1024-pixel SAM features. The decoder uses the separately stored Llama output head.

```bash
trtmc build deepseek-community/deepseek-vl-7b-chat --precision fp16 \
  --max-sequence-length 672 --output deepseek-vl-7b-chat.bundle
trtmc run deepseek-vl-7b-chat.bundle --image families/deepseek_vl_hybrid/tests/data/stop-sign.png \
  --prompt "Read the word on the sign. Answer with only the word." --max-new-tokens 8
```

The precision setting identifies FP16 checkpoint weights. The TensorRT graphs
compute in FP32, including attention, normalization, residuals and logits.
The runtime accepts one user message with an RGB image followed by optional text, uses batch size one
and stops at the tokenizer's chat EOS. Bundle capacity is 640 to 2048 tokens
including the 576 image tokens and the chat prompt. PNG fixture
licenses are recorded in [ASSET_LICENSES.md](../../ASSET_LICENSES.md).
