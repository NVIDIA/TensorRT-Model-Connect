# Qwen3.8 Flash-Next

This family is for the prepared `nvidia/Qwen3.8-Flash-Next-NVFP4`
checkpoint (`qwen4_exp`). Ordinary generation is the default. It does not
calibrate a new checkpoint or claim other Qwen checkpoints. The target accepts text and image/video input and
returns text. The prepared NVFP4 experts, FP8 lexical table, and both generation
EOS IDs are preserved; `fp16` denotes runtime activation precision.

```bash
trtmc qwen3_8_flash_next build /path/to/snapshot \
  --task vision_language_generation --precision fp16 --max-sequence-length 8192 \
  --edge-builder-python /path/to/edge-builder-env/bin/python -o model.bundle
```

The Edge path needs a Model Connect build linked to the matching Edge-LLM 0.12
C++ SDK and an isolated 0.12 Python builder environment. It uses the official
LLM and visual builders and preserves the provider's chat template and checkpoint
identity checks when relocating their outputs. The C++ runtime receives a
checkpoint directory extracted from the bundle, not the original model directory.

Edge 0.12.1 adds two checkpoint-direct speculative modes. Add **one** of
the following to the family build command:

| Mode | Additional arguments |
|---|---|
| Embedded MTP | `--mtp-seq-len 4` (the confirmed token plus three proposals) |
| External DFlash2, chain | `--execution-variant dflash --companion draft=/path/to/Qwen3.8-Flash-Next-DFlash2` |

MTP uses the target checkpoint's embedded predictor; do not supply a companion.
For DFlash2, use the original `incoai/Qwen3.8-Flash-Next-DFlash2` snapshot,
revision `a22a1744e85c17364dcc54a6a420af7135d4c7f6`. The eight-row
block contains the confirmed token and seven proposal slots. Both modes
verify proposals with the target and use its distribution for the final tokens.
An Edge 0.12.0 installation is not a speculative offload for this family.

With Edge 0.12.1, a sampled MTP request uses the target decoder so the greedy
MTP verifier cannot override the caller’s sampling settings. DFlash2 chain
keeps verification for dense top-p and for top-k up to 128; larger top-k uses
the target decoder. Both routes stay in Edge. The request’s token budget is
checked against the decoder that actually runs.

The optional `--edge-ple-residency cached` stores the Edge lexical table on the host
and stages requested rows. The Edge default remains `resident`; this flag does not
change native storage.

If Edge preparation fails, the family warns and selects its native TensorRT
builder. Native execution does not use Edge, PyTorch inference, or ONNX. The
native bundle holds the trained language and visual stages and the selected
experts' original weight encodings. Its lexical lookup reads bounded rows from the bundle without creating a
second copy of the FP8 table. The reader also accepts the older single-section
layout. Allow space for the self-contained bundle and build staging.

With `top_k=0`, native sampling has no top-k cap, regardless of whether a
seed is supplied. Edge 0.12 accepts top-k up to 1024 and rejects requests
the SDK would silently turn greedy (for example `temperature=1, top_k=0,
top_p=1`). The default top-k-one, unfiltered request remains greedy.

On Edge 0.12.1, `--max-sequence-length` sizes the KV cache. The expanded
prompt and requested output must leave one slot when using the target decoder,
`--mtp-seq-len` slots for MTP, or eight slots for DFlash2 chain verification.
An early EOS does not make an oversized request valid.

The native vision profile has a separate budget of `min(1024, max_input_length)`
merged visual tokens per request. The budget includes every image and every temporal
group in all videos. It does not replace the language prompt limit. An oversized
provider-resized input is rejected, not silently downsampled.

See [NOTICE](NOTICE) for checkpoint terms. Exposure of a build path is not
validation of a configuration. Standalone Edge tests, Model Connect offload,
and native fallback results must be reported separately.

## Validation scope

The full checkpoint case uses the installed family runtime and the public
text, image-plus-text, and ordered-video-plus-text tasks. It checks the first ten
primes, the species in a still image, and the first and last species in a video.
Each response must match the reference after case folding and trimming outer
whitespace. The evidence records which route was actually built.

The media requests ask for full two-word common names. With the previous
wording, the released NVFP4 checkpoint answered “panda” on the still and gave
equal scores to “giant” and “panda” after “red panda,” on the video. The current
wording keeps the same images, video frames, and exact species labels. See
[issue #2841](https://github.com/NVIDIA/TensorRT-Model-Connect/issues/2841)
for the reference and native comparisons.

On a GB300, the resident Edge 0.12.1 bundles passed all three revised
requests with ordinary decoding, embedded MTP (length 4), and DFlash2 chain
decoding. The speculative runtimes reported verification rounds for every
request. The native TensorRT fallback passed the same three requests on SM80
in each of those modes. These are results for the pinned checkpoints, not a
performance comparison or a claim about other platforms.

The row-cached Edge mode was not qualified by those runs. It missed the
second species name in an earlier test with the original video prompt.

The native lexical-stage check exercises the production packed-table graph
against an independent E4M3FN reference with one and three token rows.
It does not build the language model or test generation.
