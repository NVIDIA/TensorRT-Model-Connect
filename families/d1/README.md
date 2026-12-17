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

## Licenses

The checkpoint and its code are distributed by Liquid AI under the LFM Open License v1.0; users obtain
them separately under that license. `NOTICE` lists the upstream sources whose behavior this family
reproduces. `runtime/unicode_tables.h` holds the general categories L* and N* of Unicode 16.0, under
the Unicode License v3 (`UNICODE_LICENSE.txt`); it is generated from Python's `unicodedata`
(Unicode 16.0.0) as consecutive code-point ranges of the categories starting with `L` and `N`.
