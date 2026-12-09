# Building Qwen4-MoE

Use the family command for single-GPU Qwen4-35B-A3B. A matching Edge 0.12.1
C++ SDK, plugin and Python builder enable checkpoint-direct offload. The Python
builder can be installed from the published package or the tagged source. If
it is in a separate environment, pass its interpreter using
`--edge-builder-python /path/to/env/bin/python`. Installing Python alone does
not install the Model Connect family runtime or a matching native SDK.

```sh
trtmc qwen4_moe build "$FP16_MODEL" --task images_text_to_text \
  --precision fp16 --max-sequence-length 4096 -o model.bundle

trtmc qwen4_moe build "$NVFP4_MODEL" --task images_text_to_text \
  --precision fp16 --quantization nvfp4 --max-sequence-length 4096 -o mixed.bundle
```

Use the original `Qwen/Qwen4-35B-A3B` for the first command and
`RadixArk/Qwen4-35B-A3B-NVFP4` for the second. The latter stores packed expert
weights and quantized per-layer embeddings; specifying `nvfp4` does not
quantize the original checkpoint.

- Use `--edge-builder onnx` for the official ONNX export and native engine
  builders. This requires the Edge exporter dependencies in the selected
  interpreter and an ONNX-enabled C++ SDK. The default is `checkpoint`.
  The FP16 DFlash2 ONNX path lacks the required per-layer lexical embeddings
  in Edge 0.12.1; the family uses native TensorRT instead for that request.
- For the embedded multi-token predictor, add `--mtp-seq-len 4`.
- For DFlash2, add `--execution-variant dflash --companion draft="$DRAFT_DIR"`.
  The draft is the local `RadixArk/Qwen4-35B-A3B-Dflash2` checkpoint, not
  another copy of the target. The default is chain verification.
- For greedy DDTree on the mixed target, also add
  `--spec-draft-top-k 4 --spec-verify-tokens 32`. This is a branching tree,
  not a wider chain. Do not combine an external draft with the embedded MTP
  option.

The family warns and builds a pure TensorRT fallback if Edge preparation
fails. Mixed NVFP4 deployments use the Edge runtime’s bounded per-layer
embedding cache rather than loading the entire lexical table into GPU
memory. The family sizes the cache for its single-request input profile and
keeps the packaged checkpoint shards accessible for the runtime’s lifetime.
This changes runtime storage, not the engine build or model precision.

The cached mixed-checkpoint runtime can execute both ordinary checkpoint-direct
and ONNX bundles on a 32 GiB SM120 at 4095 input / 4096 KV capacity.
Dispatch attempts the requested build rather than selecting native by GPU SKU
or installed memory. Engine construction and successful inference do not by
themselves establish reference accuracy.

Use `trtmc inspect model.bundle` to identify what actually ran: the offload
contains `edge_llm.json`; a native bundle contains `decoder_layout.json`.
The SDK executes the backend recorded in the bundle. Native tree verification
evaluates each candidate against its actual target prefix; Edge uses a packed
verification engine. Matching a native target does not establish agreement
with the independent model reference.

## Validation scope

The family E2E compares generated token IDs to an independent PyTorch
reference for both raw text and an image question and checks the decoded
image answer. On SM100, ordinary FP16 and embedded MTP (width 4) passed both
checks with native TensorRT and checkpoint-direct Edge. Native FP16 DFlash2
chain also passed both. The speculative E2Es require verification rounds
for both requests. These results do not include a video-task bundle.

On 32 GiB SM120 targets, both builders ran all four mixed NVFP4 image-bundle
profiles: ordinary, MTP (width 4), DFlash2 chain (top-k 1, 8 verification
nodes), and DFlash2 tree (top-k 4, 32 nodes). Each bundle handled both
the image prompt and a raw-text request. Only the two ONNX DFlash2 profiles
matched both stored SM80 reference outputs token-for-token. Neither of those
profiles, nor any of the other six, matched both outputs of the independent
RTX PRO 4500 Blackwell reference. The independent references themselves differ;
these measurements do not isolate a hardware or runtime defect.
On a GB300, the ordinary ONNX bundle passed both image and raw-text checks
against the same-platform PyTorch reference. Checkpoint-direct MTP matched
the image but not the raw-text tokens. Neither result qualifies a different
deployment. Mixed native
ordinary, MTP and DFlash2 chain also missed the raw-text reference. None of
these results qualifies a different builder route, video input, or tree policy.

For video, all eight mixed NVFP4 SM120 profiles built and ran. Each named the
two animals in the correct order for both the forward and reversed clips.
Only checkpoint-direct DFlash2 chain matched the stored reference token IDs
for both clips, and none matched the raw-text control token-for-token. These
video profiles are runnable but not accuracy-qualified.
