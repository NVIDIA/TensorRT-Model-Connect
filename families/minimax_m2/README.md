# MiniMax-M2.5

This owner implements bounded text continuation for
[`MiniMaxAI/MiniMax-M2.5`](https://huggingface.co/MiniMaxAI/MiniMax-M2.5)
at revision `36f171c15db66576b4b40a4011eb77fe9ac770c2`.
Its first precision profile evaluates the dequantized checkpoint in FP32.
The source E4M3 weights and their FP32 128 by 128 block scales remain packed
in the bundle. The native runtime pages only the projections being used and
passes their stored bytes to TensorRT, which expands them to FP32 inside the
engine. BF16 and FP32 checkpoint matrices (embeddings, router, `lm_head`) keep
their stored type until the engine widens them.

The topology has 62 layers, 48 query heads, eight key/value heads, and 256
experts with eight selected for each token. Q/K normalization spans each
projection before head splitting. RoPE rotates the first 64 coordinates of
each 128-coordinate head. Sigmoid scores plus the checkpoint's correction
bias select experts; the unbiased selected sigmoid scores determine the
normalized mixture weights. These semantics are owned here independently
of the M3 and H3 families.

## Build and execute

Prepare this family's declared optional dependencies using the repository's
DevToolkit. Supply a local snapshot of the pinned checkpoint.

```python
from pathlib import Path
from tensorrt_model_connect import BuildRequest, build

build(
    BuildRequest(
        model_dir=Path("/checkpoints/MiniMax-M2.5"),
        output_path=Path("minimax-m2.5-fp32.bundle"),
        family="minimax_m2",
        task="text_continuation",
        precision="fp32",
        max_sequence_length=128,
        tensor_parallel_size=1,
    )
)
```

Build `trtmc_model_minimax_m2` and `trtmc_backend_trt`. Load the resulting
bundle through `trtmc::Model` and acquire its `trtmc::TextContinuation`
task. The task accepts a literal text prefix or token IDs. Apply any desired
chat template before submitting the prefix. `max_new_tokens` controls greedy
continuation; the combined prefix and requested output must fit the bundle's
capacity, between two and 128 tokens. Each step recomputes the prefix.

The FP32 profile compares against FP32 Torch inference after applying the
checkpoint's block scales. It does not reproduce dynamic FP8 activation
quantization. MTP, tensor/context parallelism, mixed precision, multimodal
input, and persistent KV cache are outside this initial profile.

## Performance

Each step pages the projections it uses from the bundle. Moving the block
scale expansion from the host into TensorRT keeps the logits unchanged (FP32
expansion is exact) and copies one byte per weight instead of four. One step
(native logits consumer, TensorRT 11.5, page cache warm, best of two runs):

| Prefix tokens | B200 before | B200 now | B300 before | B300 now |
|---|---|---|---|---|
| 1 | 33.9 s | 5.2 s | 31.8 s | 7.5 s |
| 5 | 90.2 s | 8.1 s | 76.6 s | 13.0 s |
| 27 | 218.0 s | 14.2 s | 184.8 s | 29.1 s |
| 119 | 415.1 s | 24.1 s | 517.3 s | 51.7 s |

The step time grows with the prefix because there is no KV cache: every step
recomputes the prefix and reads every expert any prefix token selects. A
cached decode step would read only the eight experts of one token, about the
one-token time above.

## Verification

The family owns tests for checkpoint ownership, incompatible topology
rejection, native E4M3 decoding, partial block scale indexing, invalid weight
payloads, independent checkpoint logits, and repeated C++ SDK use.

```bash
export TRTMC_NATIVE_BUILD_DIR=/absolute/native-build
export TRTMC_RUNTIME_ROOT="$TRTMC_NATIVE_BUILD_DIR"
export LD_LIBRARY_PATH="$TRTMC_RUNTIME_ROOT:$LD_LIBRARY_PATH"
export TRTMC_MINIMAX_M2_MODEL_DIR=/checkpoints/MiniMax-M2.5
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/minimax_m2/tests --e2e-model minimax_m2 -q
```

The full checkpoint test checks every logit for finiteness, bounds maximum
absolute error by 0.003, requires identical greedy token selection, and verifies
the text and token IDs from two native Task requests. Its independent Torch
reference implements the equations in the pinned upstream
[`modeling_minimax_m2.py`](https://huggingface.co/MiniMaxAI/MiniMax-M2.5/blob/36f171c15db66576b4b40a4011eb77fe9ac770c2/modeling_minimax_m2.py).
Generated bundles, reference arrays, logs, and evidence remain local.

For large checkpoints, set `TRTMC_MINIMAX_M2_BUNDLE` to an existing bundle
or a destination on scratch storage. The test reuses that file when present;
use a fresh destination after changing builder or graph code.

Bundles built before TensorRT expanded the weights still load; their
projections are expanded on the host as before.
