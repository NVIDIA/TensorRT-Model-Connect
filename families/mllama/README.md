# Mllama (Llama 3.2 Vision)

This family owns `MllamaForConditionalGeneration` checkpoints (`model_type:
mllama`). The E2E checkpoint is `meta-llama/Llama-3.2-11B-Vision-Instruct` at
revision `9eb2daaa8597bf192a8b0e73f848f3a102794df5`. It is gated: downloading
it needs a Hugging Face token whose account has accepted the Llama 3.2
Community License on the model page.

## Inventory and boundaries

| Input | Output | Task | Execution |
| --- | --- | --- | --- |
| User and assistant turns with exactly one RGB image in a user turn | Text | `images_text_to_text` | Greedy autoregressive |

The family runs the complete tiled vision model (32 local and 8 gated global
layers), the multimodal projector and the 40-layer text model with its 8
cross-attention layers. The only precision is `bf16`, the checkpoint's storage
type; `fp16`, `fp32` and quantization are rejected. The family does not
implement sampling (the checkpoint's generation config samples with
temperature 0.6 and top-p 0.9; the runtime decodes greedily), beam search,
batching, tensor or context parallelism, system messages, tools, text-only
prompts or more than one image per request.

## Build

```sh
python -m tensorrt_model_connect build /path/to/Llama-3.2-11B-Vision-Instruct \
  --family mllama --task images_text_to_text --precision bf16 \
  --max-sequence-length 2048 -o llama-3.2-11b-vision-instruct-bf16.bundle
```

`--max-sequence-length` (default 2048) is the decoder's self-attention cache
capacity: the rendered prompt plus all generated tokens but the last. The image
occupies one prompt token (`<|image|>`); its 6,404 keys (4 tiles x 1,601
patches) live in separate cross-attention buffers. Longer requests fail instead
of being shortened. The bundle holds two TensorRT engines built directly with
the TensorRT Python API, `vision.plan` (1.8 GiB) and `decoder.plan`
(19.1 GiB, of which the FP32 language-model head is 2 GiB), the checkpoint's
`tokenizer.json` and `runtime.json`; a build takes about 3 minutes on one
GB300 and needs about 21 GB of free disk for the bundle. Building needs `safetensors` and `torch` to read weights (see
`requirements.txt`). Both transformers 4.x and 5.x checkpoint layouts are
accepted. The build renders the checkpoint's chat template on every
conversation shape the runtime accepts and refuses it unless the result equals
the native prompt assembly, which reproduces the released template.

## Runtime behavior

The runtime follows Meta's reference model, which transformers 4.54.1
reproduces, and the checkpoint's saved processor, `MllamaImageProcessor`:

- The image keeps its aspect ratio. The processor picks the tile grid of at
  most 4 tiles of 560x560 that needs the smallest upscale (else the mildest
  downscale, ties to the least area), resizes the image onto it with Pillow
  13's bilinear filter (reproduced exactly; an image that already fits is not
  resized), pads the canvas with black, rescales by 1/255, normalizes with the
  CLIP mean and std and splits it into row-major tiles. The unused tiles are
  zero and masked. The E2E loads the reference processor with
  `use_fast=False`: transformers otherwise selects the torchvision processor
  on newer releases, which resamples differently.
- The projector reads the vision tower's final state and, for each listed
  intermediate layer (3, 7, 15, 23, 30), that layer's input, as Meta's
  reference and transformers up to 4.54 do. transformers 4.55 and later
  (checked through 5.27) read each listed layer's output instead, one layer
  later; this family does not follow them.
- The prompt is the released chat template with the generation prompt:
  `<|begin_of_text|>`, then per turn `<|start_header_id|>role<|end_header_id|>\n\n`,
  its parts (`<|image|>` for the image) and `<|eot_id|>`, then the assistant
  header. With an image and no system message the template emits no system
  block. A system message is refused because the template stamps it with the
  current date. Text that contains an added-token string is refused rather than
  tokenized as that token.
- Text before `<|image|>` attends uniformly to all 6,404 image positions,
  padding tiles included, as the reference's all-zero mask row does, and its
  cross-attention MLP output is zeroed. The image token and every later and generated token attend to the
  image's real tiles only.
- The vision engine computes each cross-attention layer's image keys (with the
  key RMSNorm) and values once per request; the decoder engine serves both
  the prompt and each generated token over a fixed self-attention cache.
  Attention scores and softmax, normalization statistics, activations and the
  language-model head (FP32 weights, FP32 logits) run in FP32; the other matrix
  products and the residual stream are BF16.
- Decoding is greedy and stops at the checkpoint's EOS ids (128001, 128008,
  128009) or after `max_new_tokens` (default 64). Special tokens are skipped
  in the decoded text and, as the released `tokenizer_config.json` requests
  (`clean_up_tokenization_spaces`), the reference's space clean-up before
  punctuation is applied.

## Validation

For the official E2E, provide `TRTMC_MLLAMA_MODEL_DIR` (or a Hugging Face
token with access), `TRTMC_NATIVE_BUILD_DIR` and `TRTMC_RUNTIME_ROOT` (a build
with `-DTRTMC_BUILD_FAMILIES=mllama -DTRTMC_BUILD_TESTS=ON` and the targets
`trtmc_model_mllama` and `test_mllama_sdk_cpp`):

```bash
PYTHONPATH=core/builder:apps/benchmark:. python3 -m tools.model_ci validate
MODEL=mllama python3 -m tools.ci pipeline setup  # isolated reference environment
PYTHONPATH=core/builder:apps/benchmark:. python3 -m pytest \
  families/mllama/tests --e2e-model mllama -q
ctest --test-dir build -R '^mllama_runtime$' --output-on-failure
```

The E2E builds the bundle, runs six requests through the public C++
`images_text_to_text` Task, and compares them with the transformers model in
FP32 (eager attention, TF32 off) given the same images, messages and greedy
decoding. That reference runs transformers 4.54.1 in an isolated
environment (`tests/requirements.txt`, `tests/reference.py`); the checkout's
transformers 5.2 serves the unit tests only. The images reach four tile grids: the shared test photograph (1x2),
a small scene (one tile and three padding tiles), a tall scene (2x1) and a large
square scene (2x2); one request is a two-turn conversation.

- Teacher-forced near tie: the FP32 reference, forced through the native
  tokens on its own generation path, must rank every native token within 0.15
  logit of its top logit (`tests/thresholds/`). This is about twice the
  largest gap measured on GB300 with TensorRT 11.4 over 42 requests (the six
  E2E requests and 36 image/prompt pairs: 12 repository test images, 3
  prompts): 0.069 logit, with 4 generated tokens below the FP32 argmax and 39
  of 42 answers identical to the reference. The BF16 vision tower causes it:
  given the reference's FP32 image keys and values, the engines' worst gap
  is 0.022, and a fully FP32 vision tower (6 times slower) also reaches 0.022.
- The native text must equal the reference processor's decoding of the native
  tokens, and each answer must contain the expected word (white, white, circle,
  blue, 4, outdoors).
- Inputs: the native prompt ids, the native image tiles (bit-exact), the
  aspect-ratio id and tile mask must equal the reference processor's, and the
  native decoding of the reference tokens must equal the reference text
  (`mllama_input_check`).

The CPU CTest `mllama_runtime` checks the tile-grid and resize-size choice
against values from the reference functions, the chat rendering and its
refusals, and the decode clean-up. The premerge E2E needs access to the gated
checkpoint and a GPU with room for the FP32 reference (about 44 GB) next to the
engines (about 20 GB).

This does not establish performance or deployment qualification, support for
other Mllama checkpoints (for example the 90B model or the base 11B model,
whose chat template differs), or other precisions.
