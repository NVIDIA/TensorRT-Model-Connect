# Idefics3 image and question to text

The `idefics3` family runs `Idefics3ForConditionalGeneration` checkpoints as the
`images_text_to_text` Task: one image and one question in, greedy text out.
Validated checkpoint: `HuggingFaceTB/SmolVLM-500M-Instruct` at revision
`a7da5b986cb59b408707209984f360a5f4ad7e47` (stored as BF16; a 12-layer, width
768 vision encoder and a 32-layer, width 960 Llama decoder).

## Build and run

```bash
python -m tensorrt_model_connect build HuggingFaceTB/SmolVLM-500M-Instruct \
  --revision a7da5b986cb59b408707209984f360a5f4ad7e47 \
  --max-sequence-length 1536 -o smolvlm-500m-instruct.bundle     # fp16 by default
trtmc run smolvlm-500m-instruct.bundle --image photo.jpg \
  --prompt "What type of vehicle is shown?" --max-new-tokens 32
```

- Request: one user message with one image followed by one non-empty question.
  Decoding is greedy; `max_new_tokens` defaults to 64.
- Image: the checkpoint's processor, ported to the native runtime: the image is
  resized so its longer side is 2,048 pixels, split into 512 x 512 tiles plus
  one global view, and every view gives 64 image tokens. The vision engine runs
  once per view.
- `--max-sequence-length` (default 1536) is the fixed decoder length: the
  prompt and the generated tokens must fit in it. The decoder has no KV cache;
  every generated token runs the whole fixed-length sequence again.
- `--precision`: `fp16` (default), `fp32` or `bf16`. Norms, RoPE, the attention
  scaling, mask and softmax run in fp32 in every precision; the patch
  convolution reads the fp32 pixels in fp32. Engine inputs and logits stay fp32,
  so the runtime is the same for every precision. Batching, parallelism,
  quantization and the image-size options are refused.

## Precision and speed

FP16 is the default build; `--precision fp32` still builds the full-precision
engines. Measured with TensorRT 11.4 at batch 1 on the repository's test
photograph (13 views), 32 generated tokens; the bundle's engines run from the
TensorRT Python runtime in the order the native runtime runs them (every view,
then one decoder call and a host argmax per token):

| GPU | Precision | Decoder ms/token | Vision ms/view | Request ms | Bundle MiB |
|---|---|---|---|---|---|
| B200 | fp32 | 32.15 | 5.95 | 1,117 | 1,950 |
| B200 | fp16 (default) | 4.62 (6.96x) | 0.754 | 168 (6.65x) | 986 |
| B200 | bf16 | 4.42 | 0.805 | 163 | 985 |
| B300 | fp32 | 30.90 | 5.71 | 1,074 | 1,950 |
| B300 | fp16 (default) | 4.31 (7.17x) | 0.717 | 157 (6.84x) | 985 |
| B300 | bf16 | 4.33 | 0.773 | 160 | 985 |

TensorRT 11.1 (B200): 33.19 ms (fp32) and 5.76 ms (fp16) per token, 1,154 and
205 ms per request.

Quality against Transformers in FP32 (eager attention, TF32 off),
teacher-forced along its greedy tokens: two questions on the test photograph,
its mirror image and six stress images (noise, black, white, a 2048 x 256
noise strip, a tall strip and a 48 x 32 image), up to 32 tokens each; six
fp16 builds (three per GPU) on B200 and B300, TensorRT 11.4:

| Engine | KL per request (mean) | Top-1 agreement | Greedy text equal | Largest reference gap at a native token | Non-finite logits |
|---|---|---|---|---|---|
| fp32 | below 7e-11 | 100% | 9 of 9 | 0 | 0 |
| fp16 | 1.2e-6 to 3.0e-4 | 96.9% to 100% | 8 to 9 of 9 | 0.018 | 0 |
| bf16 | 1.3e-4 to 1.1e-3 | 93.8% to 100% | 6 of 9 | 0.099 | 0 |
| Transformers FP16 | 3e-6 to 1.6e-5 | 100% | - | - | 0 |
| Transformers BF16 (checkpoint precision) | 1.3e-4 to 7.4e-4 | 93.8% to 100% | - | - | 0 |

Against the Transformers BF16 model, the checkpoint's own precision, the KL is
1.0e-4 to 9.0e-4 for the fp16 engine and 2.8e-4 to 1.6e-3 for the bf16
engine: the fp16 engine is closer to the FP32 model than the BF16 reference
is. bf16 is not the default because it moves greedy texts more often (on
TensorRT 11.1 one of its native tokens trails the reference by 0.256).

## Validation

`tests/test_e2e.py` builds each manifest's bundle from the pinned checkpoint
and asks the native CLI two questions about the repository's test image:

- the native image processor and prompt tokenizer reproduce the reference
  processor's `pixel_values` (within 2e-7) and `input_ids` (exactly);
- the fp32 case (`smolvlm-500m-instruct`) must reproduce the greedy token ids
  and text of Transformers in FP32;
- the fp16 case (`smolvlm-500m-instruct-fp16`, the default precision) is
  checked with teacher forcing: every native token must be the FP32
  reference's greedy choice given the native prefix, or trail it by at most
  0.1 logit (`tests/thresholds/`, the tolerance of the `smolvlm` family's FP16
  case); the returned text must be the reference tokenizer's decoding of the
  native tokens, and generation must stop at the end token or the token limit.
  Measured on B200 and B300: no native token trails the reference.

```bash
TRTMC_BINARY=<build>/trtmc TRTMC_RUNTIME_ROOT=<build> TRTMC_NATIVE_BUILD_DIR=<build> \
  python -m pytest families/idefics3/tests --e2e-model idefics3 -v
```

## Quantization

FP8 and NVFP4 are not used, and the builder refuses quantized builds. The
decoder has about 0.36B parameters, and it recomputes all 1,536 positions for
every generated token, so its GEMMs have 1,536 rows; FP8 could speed them up,
but it was not measured. Two simpler steps come first: the 16-bit default
above (about 7x per token), and a KV cache, which turns each step into a
one-row pass as in the `smolvlm` family (3.2 to 3.6 ms per token in fp16
there, for a decoder of the same size). With one row per step the decoder is
bound by kernel launches and small GEMMs, not by weight reads, and 8-bit or
4-bit weights give little: FP8 on the fp16 engine of `gpt-neo-125m` was 1.10x
faster in decode but raised wikitext-2 perplexity by 9% to 10%, and was not
shipped (see `families/gpt_neo/README.md`). FP8 and NVFP4 were not measured
on GPU for this family.
