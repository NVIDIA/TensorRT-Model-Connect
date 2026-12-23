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
type; `fp16` and `fp32` are rejected. `--quantization fp8` runs the language
model's projections as FP8 GEMMs (see Quantization); other quantizations are
rejected. The family does not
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

## Quantization

```sh
python -m tensorrt_model_connect build /path/to/Llama-3.2-11B-Vision-Instruct \
  --family mllama --task images_text_to_text --precision bf16 --quantization fp8 \
  --max-sequence-length 2048 -o llama-3.2-11b-vision-instruct-fp8.bundle
```

No FP8 or NVFP4 ModelOpt checkpoint of this model exists, so `--quantization
fp8` quantizes the original BF16 checkpoint while it builds the decoder engine
(`quantization.py`); FP8 weights are never stored. The default stays `none`.
The recipe follows the VLM guidelines of ModelOpt (language model only, static
per-tensor scales, max calibration) and the layer list of the public static
FP8 export `amd/Llama-3.2-11B-Vision-Instruct-FP8-KV` (all language-model
linears, not the vision model, projector or head):

| Part | Precision |
|---|---|
| q, k, v, o, gate, up and down projections of the 32 self-attention layers; q, o, gate, up and down projections of the 8 cross-attention layers | FP8 W8A8: weight scale `amax / 448`, static input scale |
| `down_proj` of layers 1, 28 and 33 (input scale more than 20 times the median of its kind) | BF16 |
| image key and value projections of the cross-attention layers (vision engine, once per request) | BF16 |
| vision model, projector, embedding, head, norms, attention core | unchanged |

The input scales in `fp8_activation_scales.json` come from ModelOpt
`FP8_DEFAULT_CFG` over 192 COCO validation images with questions and
teacher-forced news and Wikipedia answers (16 of them about 1,200 tokens long;
`calibrate_scales.py`, which makes the transformers vision encoder hand the
projector each listed layer's input, as this family does). The file is keyed
by the text config and the first values of the final norm weight; other
checkpoints raise and point to the calibration tool. The attention is explicit
(FP32 scores, softmax, matmul), so the FP8 Quantize in front of the attention
output projections builds on TensorRT 11.5. The Dequantize writes BF16 like
the unquantized GEMMs; the fused gate/up kernel is turned off. The decoder plan
shrinks from 19.1 to 11.2 GiB (the FP32 head and the embedding stay); 354 of
its 620 layers name FP8 tensors.

TensorRT 11.5, engines driven like the native runtime, request = one 2x2-tile
image, a 20-token prompt and 64 decode steps, both builds of a GPU timed in
one job (medians of 5 interleaved rounds):

| GPU | Decode step BF16 / FP8 | 512-token prompt BF16 / FP8 | Request BF16 / FP8 |
|---|---|---|---|
| B200 | 10.79 / 9.40 ms (1.15x) | 27.6 / 24.7 ms (1.12x) | 791 / 701 ms (1.13x) |
| B300 | 11.14 / 9.77 ms (1.14x) | 32.5 / 24.8 ms (1.31x) | 802 / 713 ms (1.12x) |

The vision engine (78 to 89 ms) is the same in both builds. A decode step
reads the whole fixed self-attention cache and the image keys in FP32
attention, so it is not bound by the weights alone and the gain is smaller
than the weight size suggests.

Against the FP32 Transformers model (eager attention, TF32 off) on 36
held-out COCO images with questions and teacher-forced answers (9,568 tokens;
32 answers of about 220 tokens and 4 of about 800; the calibration images and
texts are not reused), the FP8 engine has a mean KL divergence of 0.0082 (p99
0.062) and 95.4% top-1 agreement; the BF16 engine has 0.00026 and 99.2%. The
largest gap between the reference top logit and the reference logit of the
FP8 engine's choice is 1.59. B200 and B300 gave the same values. No non-finite
logit occurred in these runs or in greedy decoding from noise, black and white
images until the 2048-row cache was full.

The FP8 E2E case (`manifests/llama-3.2-11b-vision-instruct-fp8.json`) runs the
six requests of the BF16 case and requires the expected words and every native
token within 2.0 logit of the FP32 reference top logit when the reference is
forced through the native tokens (FP8: at most 0.21 on B200 and B300;
activation scales times 0.3: 3.75, with the expected words still found; times
0.1: up to 16.9).

NVFP4 (block 16, `add_dynamic_quantize`, input scale = FP8 input scale / 6)
was measured on B300 and is not used: with the MLP projections in NVFP4 and
the attention in FP8 the plan is 8.4 GiB, the decode step is 1.02x faster than
FP8 (9.64 vs 9.88 ms) and the KL is 7.9 times the FP8 KL (0.065, top-1 86.7%).
Keeping the down projections whose input scale is above 10 times the median
in BF16 lowers the FP8 KL only to 0.0075.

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
- The FP8 manifest runs the same requests and checks with a near-tie tolerance
  of 2.0 logit (see Quantization).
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
whose chat template differs), or other precisions and quantizations.
