# Qianfan-OCR

The family builds [baidu/Qianfan-OCR](https://huggingface.co/baidu/Qianfan-OCR)
for the `images_text_to_text` Task. Its native TensorRT runtime processes one
request at a time with greedy decoding. The default build uses BF16; FP32 is
available. Use `max_sequence_length` to size the prompt and generation budget.

The family follows the checkpoint's bicubic dynamic tiling and image
normalization, then inserts the projected vision tokens into the ChatML
sequence before Qwen3 prefill and cached decoding.

In BF16 builds the vision transformer and projector multiply BF16 operands
with FP32 accumulation and add the bias in FP32. With TensorRT 11.5 one
448x448 tile takes 1.7 ms on B200 and 1.5 ms on B300 (16.6 and 14.5 ms with
FP32 GEMMs).

```bash
trtmc build --model-dir /path/to/qianfan-ocr --output qianfan-ocr.bundle
trtmc run qianfan-ocr.bundle --image document.png --prompt "Read all visible text." --max-new-tokens 256
```

The family E2E cases use the pinned Transformers Qianfan-OCR implementation.
See [ASSET_LICENSES.md](../../ASSET_LICENSES.md) for the synthetic OCR images.
