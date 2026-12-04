# SmolVLM2 images and text to text

The `smolvlm` family runs SmolVLM2 (`model_type: smolvlm`,
`SmolVLMForConditionalGeneration`) as the `images_text_to_text` Task: a
conversation of system, user and assistant messages with text and image parts
in, generated text out.

Validated checkpoint: `HuggingFaceTB/SmolVLM2-500M-Video-Instruct` at revision
`7b375e1b73b11138ff12fe22c8f2822d8fe03467` (507.5 M parameters, stored as FP32).

## Build and run

```sh
python -m tensorrt_model_connect build HuggingFaceTB/SmolVLM2-500M-Video-Instruct \
  --revision 7b375e1b73b11138ff12fe22c8f2822d8fe03467 \
  --max-sequence-length 4096 -o smolvlm2-500m.bundle          # fp16 by default
trtmc run smolvlm2-500m.bundle --image photo.jpg --prompt "Can you describe this image?"
```

`--precision` accepts `fp16` (default), `fp32` (the stored precision) and
`bf16`; norms, attention scores and softmax run in FP32 in every precision.
FP16 and FP32 are validated (below); FP16 is the default because it is 2.4x
to 2.6x faster per generated token (Precision and speed, below). BF16 builds
and runs but is not qualified: over the five E2E and nine more conversations the official BF16 run perturbs the FP32
reference's logit differences about six times as much as the official FP16 run
(up to 0.50) and, in one conversation, picks a token the reference disfavors by
0.149. On the five E2E conversations its departures stay within 0.1 logit, so
the FP16 check below would not by itself reject BF16-level noise.
`--max-sequence-length` sizes the decoder cache (prompt plus generated tokens,
default 4096, at most the checkpoint's 8192 positions). An image split into
4 x 4 tiles takes 1,127 prompt tokens. Every other build option is rejected.

Task configuration: `max_new_tokens` (default 128), `temperature`, `top_k`,
`top_p`, `seed`. The defaults (`top_k` 1) give greedy decoding, the
checkpoint's generation default; `temperature` 0 is greedy as well.

## What the family implements

- **Engines.** `vision.plan` runs the SigLIP-style encoder (patch embedding,
  learned positions, 12 layers), the pixel-shuffle connector (scale factor 4)
  and the modality projection on a batch of up to 17 tiles of 512 x 512, giving
  64 text-space vectors per tile. `decoder.plan` runs the Llama decoder (32
  layers, grouped-query attention, RoPE, untied `lm_head`) over a span of input
  embeddings against fixed per-layer caches, returning the new key/value rows
  and the logits of the last row. Prompts longer than 2,048 tokens prefill in
  chunks. Token embeddings are gathered on the host.
- **Image processing**, ported from the checkpoint's `SmolVLMImageProcessor`:
  resize so the longer side is 2,048 pixels, resize to whole 512-pixel tiles,
  split into rows x columns tiles plus one global 512 x 512 view, rescale and
  normalize. Resampling is Pillow 13's fixed-point Lanczos, including its rule
  of running the vertical pass first when the height shrinks more than twice
  the width; Pillow 12 and earlier always start horizontally, so tall images
  can differ from those releases in the last bit of a pixel. Inputs are
  3-channel RGB, `UInt8` or `Float32` in [0, 1] (rounded to 8 bits, the
  processor's domain).
- **Prompt.** The checkpoint chat template (`<|im_start|>`, `Role:` before an
  image or `Role: ` otherwise, `<end_of_utterance>\n` per message, then
  `Assistant:`), each image expanded to `<fake_token_around_image><row_r_col_c>`
  plus 64 `<image>` tokens per tile, a newline per tile row, and the global
  view. Text parts may not contain the literal `<image>`, `<end_of_utterance>`
  or `<|im_start|>` tokens: the reference would read them as an image slot or
  as a message boundary, so text could otherwise pose as another role's
  message. Adjacent text parts are checked as the one run they render to, so a
  literal split across them is rejected too. A request whose image tokens alone
  exceed the context is rejected
  before its remaining images are tiled.
- **Tokenizer.** The checkpoint's byte-level BPE: literal special tokens,
  digits split one by one, the GPT-2 split expression, rank-ordered merges
  (lowest rank first, leftmost on ties, kept in a priority queue so that long
  pieces merge in O(n log n)). Like the reference, bytes without a vocabulary
  unit (21 control and invalid UTF-8 bytes) are dropped.

The shared `images_text_to_text` contract requires at least one image and one
text part per request; text-only conversations are rejected before they reach
the family.

Not implemented: video input (the checkpoint also accepts videos; this family
exposes images only), tool definitions and tool messages, reasoning parts,
batches of conversations, `--kv-cache-size` and every other build option.

## Validation

`tests/test_e2e.py` builds the bundle from the pinned checkpoint, runs five
conversations on the repository's test photograph, its mirror image and a
portrait strip of it (one image, two images, a system message plus an image, a
three-turn exchange with an assistant answer, and three images whose 2,300-token
prompt prefills in two chunks) through the public SDK
(`tests/cpp/run_model.cpp`) and compares with the
Transformers reference (FP32, eager attention, TF32 off) on the same GPU:

- the native image processor reproduces the reference `pixel_values` bit for
  bit, and the native chat rendering and tokenizer reproduce `input_ids`
  exactly (`tests/cpp/runtime_probe.cpp`);
- FP32 bundles must reproduce the reference's greedy token ids exactly;
- FP16 bundles are checked token by token with teacher forcing: every
  generated token must be the FP32 reference's greedy choice given the bundle's
  own prefix, or trail it by at most 0.1 logit (`tests/thresholds/`); a token
  the reference disfavors by more fails. The tolerance comes from the official
  PyTorch FP16 run, taken as a stand-in for TensorRT FP16: over 746 steps of 14
  conversations it perturbs the logit differences among the reference's top
  five tokens by at most 0.089 (p99 0.048). Free-running texts are not
  compared: the reference has near-ties in several conversations (top-2 margins
  of 0.010 to 0.18 within the first 16 tokens, 0.001 at token 59 of the first),
  after which greedy texts diverge without any error;
- in both precisions generation must stop at the first `<end_of_utterance>` or
  at the token limit, and the returned text must equal the reference
  tokenizer's decoding of the returned token ids.

```sh
TRTMC_BINARY=<build>/trtmc TRTMC_RUNTIME_ROOT=<build> TRTMC_NATIVE_BUILD_DIR=<build> \
  python -m pytest families/smolvlm/tests --e2e-model smolvlm -vv
```

The reference turns TF32 off and checks that FP32 matrix products run at full
precision; NGC PyTorch images enable TF32 by default.

CPU tests: `test_support.py`, `test_config.py`, `test_oracle.py` and
`test_fixtures.py` (the C++ unit fixtures recomputed with Pillow 13, the
Transformers processor and `tokenizers`), plus the CTest targets
`test_smolvlm_media` and `test_smolvlm_tokenizer`. `requirements.txt` lists what the reference
processor needs beyond the base environment.

## Precision and speed

FP16 is the default build; `--precision fp32` still builds the stored
precision. Measured with TensorRT 11.4 at batch 1, the native CLI on the
repository's test photograph (13 tiles, 876 prompt tokens, 64 generated
tokens), median of 5 runs. Request time is setup (host image processing and
the vision engine) plus prefill plus decode.

| GPU | Precision | Decode ms/token | Prefill ms | Request ms | Bundle MiB |
|---|---|---|---|---|---|
| B200 | fp32 | 8.80 | 56.3 | 879 | 1,946 |
| B200 | fp16 (default) | 3.62 (2.43x) | 27.9 | 491 (1.79x) | 1,070 |
| B200 | bf16 | 3.44 | 25.7 | 448 | 1,068 |
| B300 | fp32 | 8.50 | 55.0 | 863 | 1,946 |
| B300 | fp16 (default) | 3.24 (2.62x) | 27.5 | 466 (1.85x) | 1,068 |
| B300 | bf16 | 3.24 | 26.9 | 439 | 1,068 |

The vision engine alone takes 64.4 ms (fp32) and 9.1 ms (fp16) for the 13
tiles on B200. TensorRT 11.1 (B200) gives the same picture: 8.90 and 3.75 ms
per token.

Quality against the Transformers FP32 model, teacher-forced along its greedy
tokens: the test photograph, its mirror image and six stress images (noise,
black, white, a 2048 x 256 noise strip, a tall strip and a 48 x 32 image),
64 tokens each, B200 and B300, TensorRT 11.4:

| Engine | KL per request (mean) | Top-1 agreement | Greedy text equal | Largest reference gap at a native token | Non-finite logits |
|---|---|---|---|---|---|
| fp32 | below 4e-11 | 100% | 8 of 8 | 0 | 0 |
| fp16 | 2.0e-5 to 5.6e-5 | 98.4% to 100% | 6 to 7 of 8 | 0.009 | 0 |
| bf16 | 4.9e-4 to 8.1e-4 | 93.8% to 100% | 4 of 8 | 0.072 | 0 |
| Transformers FP16 (reference) | 1e-5 to 1.5e-5 | 98.4% to 100% | - | - | 0 |

The fp16 texts that differ leave the reference at a near-tie (the reference
prefers its own token by at most 0.009), within the 0.1 tolerance of the FP16
E2E case. The FP16 E2E case passes on B200 and B300 and now runs in premerge
next to the FP32 case.

## Quantization

FP8 and NVFP4 are not used, and the builder refuses quantized builds. The
decoder has about 0.36B parameters (32 layers, width 960) and decodes one
token per step at batch 1; in fp16 its weights are about 0.7 GB, which take
about 0.1 ms to read at B200 memory bandwidth (estimate, 8 TB/s), against
3.2 to 3.6 ms per measured step. The step is bound by kernel launches, small
GEMMs and attention over the fixed cache, not by weight reads, so 8-bit or
4-bit weights cannot give a large gain; the 16-bit default above is the real
speedup. The closest measured precedent is `gpt-neo-125m`: FP8 on its fp16
engine was 1.10x faster in decode but raised wikitext-2 perplexity by 9% to
10%, and was not shipped (see `families/gpt_neo/README.md`). FP8 and NVFP4
were not measured on GPU for this family.
