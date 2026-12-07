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

The CLIP, projector and decoder projections run as FP16 GEMMs with FP32
accumulation, like the Transformers FP16 model. RMS normalization, the
attention scores and softmax, the SwiGLU gate product and the logits stay in
FP32. Compared with FP32 projection GEMMs (TF32 off), this makes a request
(five vision tiles, a 2370-row prompt and 64 generated tokens, TensorRT 11.4)
3.3x faster on B200 and 3.1x faster on B300; a decode step takes 10.0 ms on
B200 and 10.7 ms on B300 instead of 35.2 and 34.1 ms. The engines hold FP16
weights, so the vision and decoder plans shrink from 25.4 to 14.3 GiB. Against the FP32
Transformers model on 6176 teacher-forced held-out tokens, the mean KL
divergence is 0.00004 with 99.8% top-1 agreement. The largest decoder
projection input seen in calibration is about 920, far below the FP16 limit.

The offline test manifest compares native answers and generated token IDs
with the pinned Transformers checkpoint. Fixture provenance is documented
in [ASSET_LICENSES.md](../../ASSET_LICENSES.md).
