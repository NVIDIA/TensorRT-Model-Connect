# GIT image captioning

The GIT native WordPiece tokenizer uses ICU for Unicode normalization and
character handling. Install the ICU development package (for example,
`libicu-dev` on Ubuntu) before configuring a build that includes the GIT
family. The default all-family build includes GIT.

The TensorRT builder targets one image and one request at a time. FP16 is the
default precision; `--precision fp32` builds the original FP32 graph. In FP16
the projections, the attention matrix products, the word embedding table and
the LM head run in FP16, while the patch convolution, LayerNorm, the
activations, softmax, the residual adds, the key/value cache and the logits
stay FP32.
