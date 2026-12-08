# IDEFICS

This family supports HuggingFaceM4/idefics-80b-instruct for the
`images_text_to_text` task with a single TensorRT GPU and BF16 checkpoint
weights. The native pipeline accepts a user message with one RGB image and one
text question. It generates greedily, stopping at EOS or the end of utterance.

The vision plan runs CLIP and the Perceiver once per request. Decoder stages
apply gated vision cross-attention every fourth language layer. They share the
image features and reevaluate the causal prefix for each generated token.
The input token embedding tables are gathered on the host. The bundle carries
the tokenizer, weights and plans required for offline inference.

The family tests compare generation and input preprocessing with Transformers.
See the repository's `ASSET_LICENSES.md` for the test images.
