# NanoChat

This family builds the BF16 [Chinese BabyLM NanoChat d22 step 10000 checkpoint](https://huggingface.co/l0ulan/chinese-babylm-nanochat-d22-step10000) at revision `7945c2a48ea4b4555509616b6942116782ef6295` for the `text_continuation` Task.

```bash
python -m tensorrt_model_connect build l0ulan/chinese-babylm-nanochat-d22-step10000 \
  --revision 7945c2a48ea4b4555509616b6942116782ef6295 --output nanochat.bundle
trtmc run nanochat.bundle --runtime-root /opt/trtmc/lib \
  --prompt '春天来了，公园里的花' --max-new-tokens 8 --temperature 0
```

The decoder recomputes the prefix at each step and supports one sequence on one device with up to 1024 input positions. The runtime prepends the beginning-of-sequence token to raw text. Token-ID requests are passed as supplied. The checkpoint is a base language model for plain continuation. The builder reads the weights with PyTorch's weights-only loader and extracts ranked byte vocabulary from the tokenizer artifact.
