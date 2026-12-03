# LLaVA-NeXT Mistral

This family supports [LLaVA-NeXT Mistral 7B](https://huggingface.co/llava-hf/llava-v1.6-mistral-7b-hf)
through the `images_text_to_text` Task. Build an unquantized FP16 bundle for
one GPU. The context profile supports up to 4096 total tokens and must reserve
room for the AnyRes image features and the generated answer.

A request supplies one user message with a contiguous float32 RGB image in
`[0, 1]` followed by a nonempty question. Generation is greedy. The vision
engine projects the penultimate CLIP patch states. The runtime builds the
global view and tiled views, removes spatial padding, inserts learned newline
features and places the packed rows in the Mistral prompt. A single
strongly typed decoder serves both prompt processing and subsequent tokens.
It keeps compact, per-layer grouped-query keys and values on the GPU.

The offline test manifest compares native answers and generated token IDs
with the pinned Transformers checkpoint. Fixture provenance is documented
in [ASSET_LICENSES.md](../../ASSET_LICENSES.md).
