# FSMT English-to-German translation

This family builds [facebook/wmt19-en-de](https://huggingface.co/facebook/wmt19-en-de)
for `conditional_text_generation` with the TensorRT backend on one GPU.
It takes English text or pretokenized source IDs (including the source EOS).
The bundle holds the encoder and decoder plans, the separate source and target
tokenizer tables, and the generation limits. The decoder starts with EOS and
uses the checkpoint's beam count and length penalty. The generation settings
must explicitly provide the FSMT decoder start and forced stop IDs. The returned token IDs
contain the generated EOS and omit the decoder's start token.

```sh
python -m pip install -r families/fsmt/requirements.txt
trtmc run wmt19-en-de.bundle --prompt "The train arrives in Berlin at noon." --max-new-tokens 48
```

The builder reads the safetensors checkpoint and uses the checkpoint's learned
weights and saved position tables. Install ICU development headers to build the
native family. See [NOTICE](NOTICE) for the Moses tokenizer data provenance.

FP16 is the default precision; `--precision fp32` builds the original FP32
graph. In FP16 the projections, the attention matrix products, the embedding
tables and the output projection run in FP16, while LayerNorm, the activations,
softmax, the residual adds and the logits stay FP32, and all engine inputs and
outputs keep their FP32 or INT32 types.
