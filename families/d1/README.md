# LiquidAI d1 decisions

This family implements [LiquidAI/d1-3B](https://huggingface.co/LiquidAI/d1-3B) at revision
`05b80faf55536582ad5ffb2da7456f6a653acf71` on the `structured_decision` Task. d1 is a decision
model post-trained from LFM2.5-VL-3B: given a state (text, any JSON value, images, or images alone)
and named questions, it returns option probabilities from one decoder pass per question, with no
generated tokens.

A checkpoint belongs to this family when its `config.json` declares `model_type: lfm2_vl` and
`auto_map.AutoModel: modeling_d1.D1Model` and it carries the release code (`modeling_d1.py`,
`runner.py`, `prompt.py`, `api.py`, `hybrid.py`, `lfm2_vl.py`). Other LFM2-VL checkpoints are not
claimed.

## Build and run

Start with the repository's [source-build environment](../../website/docs/getting-started/source-build.md)
and install `requirements.txt` (the reference only). Then:

```bash
cmake --build build --parallel 8 --target trtmc trtmc_backend_trt trtmc_model_d1 trtmc_cli_d1

build/trtmc d1 build LiquidAI/d1-3B \
  --revision 05b80faf55536582ad5ffb2da7456f6a653acf71 -o d1-3b.bundle

build/trtmc d1 decide d1-3b.bundle --runtime-root build \
  --record families/d1/tests/fixtures/card-triage.json
```

Add `--quantization fp8` to the build for FP8 decoder projections (see [FP8 quantization](#fp8-quantization)).

The bundle holds two BF16 engines: the SigLIP2 NaFlex vision tower with the 2x2 pixel unshuffle and
the projector, run once per image crop, and the LFM2 hybrid decoder (short convolutions and grouped
attention) over a whole prompt, which returns the last token's logits. `--max-sequence-length`
(default 8192, at most the checkpoint's 32768) bounds one prompt: the state, its image tokens and
one question. Because TensorRT engine plans are executable artifacts (TensorRT trust boundary),
CLI (`trtmc d1 decide`) and C++ SDK (`trtmc::load_task`) callers must only load bundles built
locally or obtained from an authenticated, trusted source.

## Records

A record is a JSON object with `state` (any JSON value; `null` when the images are the whole state)
and `questions`, named questions in the Decision Index schema:

| `type` | `criteria` | answer |
|---|---|---|
| `noul` | optional `{"true": ..., "false": ...}` | `noul`: P(yes) |
| `choice` (also when `type` is absent) | `{name: description or null}` | `choice`, `confidence`, `probabilities` |
| `score` | 2 to 10 level descriptions, lowest first | `score` (expected level), `confidence`, `probabilities`, `legend` |

The CLI reads image paths, strictly relative regular files inside the record file's directory, from
an `images` array (PNG or JPEG; absolute paths, parent traversal, and symlink escapes are rejected). The
response is `{"answers": {...}, "usage": {"input_tokens": n, "output_tokens": 0}}`; the Task result
also returns each question's option ids, option log-probabilities and probabilities. For C++
integration, load the bundle with `trtmc::load_task`, obtain `trtmc::IStructuredDecision`, and pass
the record without `images` in `StructuredDecisionRequest::document` and the decoded RGB images
(values 0 to 255, one frame) in `images`.

## How it follows the release

The native runtime reproduces the release code, not an approximation of it:

- the prompt: the state as text or as `json.dumps(state, ensure_ascii=False, indent=2)`, the
  question block of each type, the single-token option codes (native letters, `A`..`Z`, `00`..`99`
  and the release's fallback pool), and the chat markup;
- the token layout and usage: one question is tokenized with its whole prompt; several questions
  share the tokenized state and add their own question tokens, and `input_tokens` counts the state
  once, as the release does;
- the tokenizer: the checkpoint's byte-level BPE with its Split pattern and `ignore_merges`;
- the images: the release's 1-megapixel cap (Pillow 13 bicubic), then the LFM2-VL processor (smart
  resize, 512-pixel tiles and a thumbnail for large images, torchvision's uint8 bicubic antialias
  resize, normalization, patch cut) and the image token markup;
- the readout: the log-softmax of the last logits, each option's best single-token form, and a
  softmax over the options.

On the tested host-parity fixtures (`tests/test_host_parity.py`), prompts, token ids, usage, readout
ids and crop normalized pixels are bit-exact with the upstream `AutoTokenizer` + `Lfm2VlProcessor`
reference (`tests/reference.py`, `trust_remote_code=False`). Two choices differ on purpose from the
checkpoint's own runner: each question of a record runs its own pass (the checkpoint runner packs
the questions into one tree: the same function, other BF16 kernels), and a question `type` other
than `noul`, `choice` or `score` is refused (the checkpoint runner reads it as `choice`). JPEG files
are decoded by the CLI with stb_image, which can differ from Pillow by a few levels; tested 8-bit
and 16-bit grayscale PNG fixtures match Pillow bit-for-bit.

## Validation

```bash
hf download LiquidAI/d1-3B --revision 05b80faf55536582ad5ffb2da7456f6a653acf71
TRTMC_RUNTIME_ROOT="$PWD/build" TRTMC_NATIVE_BUILD_DIR="$PWD/build" \
PYTHONPATH=core/builder:apps/benchmark:. \
python -m pytest families/d1/tests/test_e2e.py --e2e-model d1 -q
```

The E2E compares every question across the 5 published cases (`tests/manifests/d1-3b.json` and
`tests/fixtures/`) with upstream `transformers.Lfm2VlForConditionalGeneration` + `Lfm2VlProcessor`
(`trust_remote_code=False`, `use_safetensors=True`, BF16 on CUDA) and compares the record's answers
and usage. `tests/test_host_parity.py` compares the native C++ tokenizer, image processor, and prompt
engine against `AutoTokenizer` + `Lfm2VlProcessor` (`trust_remote_code=False`) with no GPU: the
token ids of every pass, the usage, the readout ids and every crop's normalized pixels must be equal
on the tested records.

The E2E test tolerances are 0.05 for option probabilities and answer values, 0.02 for the options'
log-probability mass, and exact top-option agreement on every question, plus exact token-usage
equality on each full record.

## FP8 quantization

`--quantization fp8` (default `none`) builds the decoder projections as FP8 GEMMs. LiquidAI publishes
no FP8 or NVFP4 d1 checkpoint; its `LiquidAI/d1-3B-w8a8` uses torchao INT8 with dynamic per-row
activation scales, which this path does not consume. The FP8 build takes that checkpoint's layer list
and quantizes the BF16 checkpoint during the build (`quantization.py`); no FP8 weight and no scale
file is stored or downloaded.

- Quantized (W8A8, e4m3): in every decoder layer, the conv block's `in_proj` and `out_proj`, the
  attention `q_proj`, `k_proj` and `v_proj`, and the SwiGLU `w1`, `w3` and `w2` (158 of the 166
  decoder projections). Weight scale `max(abs(weight)) / 448` per tensor;
  static per-tensor activation scale `max(abs(input)) / 448`; both rounded up to a BF16 value;
  BF16 Dequantize and GEMM output.
- Not quantized: the vision tower and projector (the same vision graph as the BF16 bundle), the attention output projection (FP8 there needs a Quantize right after TensorRT's fused
  attention, which TensorRT 11.5 does not build; not re-measured for d1), the short convolution, the embedding and tied output
  head, and the norms.
- Calibration runs in every FP8 build (about 35 s on one GPU): 30 fixed decision prompts (support
  messages, JSON states, two long states, and synthetic images from 256 x 256 to 1024 x 1024,
  written in `quantization.py`), one pass per question through upstream `Lfm2VlForConditionalGeneration`
  (`trust_remote_code=False`), with forward hooks taking the largest input magnitude of each
  projection. It needs `requirements.txt` and CUDA.

Measured with TensorRT 11.5.0.63, `--max-sequence-length 8192`, one record per call (the full
`decide` call of the native Task: images, vision engine, one decoder pass per question), median of
20 calls, best of 3 (B200) or 5 (B300) interleaved rounds:

| Record (input tokens, questions) | B200 BF16 | B200 FP8 | B300 BF16 | B300 FP8 |
|---|---|---|---|---|
| card-triage (140, 3) | 12.98 ms | 9.85 ms (1.32x) | 12.61 ms | 11.63 ms (1.08x) |
| json-routing (126, 1) | 4.27 ms | 3.36 ms (1.27x) | 4.36 ms | 3.89 ms (1.12x) |
| long-state (4112, 2) | 50.04 ms | 36.63 ms (1.37x) | 59.88 ms | 45.32 ms (1.32x) |
| news article (392, 3) | 15.71 ms | 12.41 ms (1.27x) | 16.17 ms | 14.16 ms (1.14x) |
| shapes, 1 image (290, 2) | 75.58 ms | 74.80 ms (1.01x) | 91.88 ms | 90.47 ms (1.02x) |
| tiles, 1 image of 10 tiles + thumbnail (1846, 1) | 534.48 ms | 514.19 ms (1.04x) | 655.94 ms | 671.08 ms (0.98x) |

Image records are bound by the vision engine and the image preprocessing, which FP8 does not
change. The bundle shrinks from 7299 to 5012 MiB (decoder plan 5152 to 2864 MiB).

Quality against the BF16 Transformers reference on 240 held-out records (310 questions: AG News
topics, SST-2 sentiment, Yelp stars, CNN/DailyMail articles with three questions, bean-leaf and
CIFAR-10 images; none of them is in the calibration set), B200:

| Build | Mean / p95 / max option probability error | Same top option | Label accuracy | Non-finite |
|---|---|---|---|---|
| BF16 engine | 0.0038 / 0.027 / 0.050 | 99.4% | 84.1% | 0 |
| FP8 | 0.0103 / 0.036 / 0.111 | 98.7% | 83.2% | 0 |

The FP8 E2E cases (`tests/manifests/d1-3b-fp8.json`, the same records as the BF16 cases) allow an
option probability error of 0.2: the six-option `worst` question of long-state moves by 0.078
(B200) to 0.095 (B300); every other question stays within 0.003. Builds with activation scales x0.3
fail that case (0.52 and another top option); x0.1 fails all 5 cases.

Measured and not shipped:

- NVFP4 for `w1`, `w3` and `w2` (other projections FP8): 1.07x to 1.24x the FP8 speed on B200
  and 0.99x to 1.11x on B300 on text records (FP8 then built without the w1/w3 dual-GEMM fusion),
  but 2x the FP8 mean error (0.020 to 0.021), 2.2x to 2.7x its p95 error (0.087 to 0.094) and
  twice its top-option changes (97.7% to 98.1% agree, FP8 99.0%).
  NVFP4 for every projection is worse (mean 0.026, max 0.24 to 0.26).
- FP8 weight-only (W8A16): the weight Dequantize is not fused into the GEMM; about 0.67x the BF16
  speed on B200.
- FP32 Dequantize: same quality, 5% to 10% slower than BF16 Dequantize. Keeping the two outlier
  projections (layer 4 `w2` and layer 29 conv `out_proj`, input range above 20x the median of their
  kind) in BF16 did not lower the error.

## Licenses

The checkpoint and its code are distributed by Liquid AI under the LFM Open License v1.0; users obtain
them separately under that license. `NOTICE` lists the upstream sources whose behavior this family
reproduces. `runtime/unicode_tables.h` holds the general categories L* and N* of Unicode 16.0, under
the Unicode License v3 (`UNICODE_LICENSE.txt`); it is generated from Python's `unicodedata`
(Unicode 16.0.0) as consecutive code-point ranges of the categories starting with `L` and `N`.
