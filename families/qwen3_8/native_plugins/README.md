# Qwen3.8 Gated DeltaNet prefill plugin (cuTile and CUDA)

A TensorRT plugin for the Gated DeltaNet (GDN) block of Qwen3.8 in the prefill engine. It replaces
steps 3-10 of the block (conv1d + SiLU, gate/beta, delta rule, gated RMSNorm). The input
projections (qkv, z, a, b) and `out_proj` stay TensorRT matmuls. Batch is 1.

| Plugin | Tokens per call | Python entry point | Kernels |
|---|---|---|---|
| `Qwen38GdnPrefillTileGym` | fixed T, or a runtime T up to the engine maximum (`dynamic`); `valid_len` for a padded last chunk | `add_gdn_prefill_plugin` | `cutile/gdn_prefill.py` (conv, conv state, gate, intra-chunk, inter-chunk, norm) |

The kernels are adapted from [NVIDIA/TileGym](https://github.com/NVIDIA/TileGym) (MIT). The
inter-chunk stage (the state chain) is the CUDA kernel `gdn_chain_inter.cu`, compiled with NVRTC,
on GPUs where it has been validated (sm_120); elsewhere it is the cuTile kernel.

## Files

| File | Role |
|---|---|
| `../cutile/gdn_prefill.py` | cuTile kernels |
| `gdn_chain_inter.cu` | CUDA state-chain kernel (sm_120) |
| `gdn_prefill_plugin.cpp` | `IPluginV3` plugin: loads the cubins with the CUDA driver API and launches them in order |
| `cubin_launch.h` | Cubin loading and launch helpers |
| `gdn_plugin_builder.py` | Build time: compiles the cubins for the device arch, builds and loads the plugin `.so`, adds the layer |
| `CMakeLists.txt` | Builds the plugin `.so` (needs TensorRT and CUDA headers, links libcuda) |
| `../tests/test_gdn_plugins.py` | One-plugin engines vs an fp32 reference (static padding cases, chunked prompt, dynamic row counts) |

The cubins are stored in the serialized plugin fields, so the engine is self-contained. The
runtime process must load the plugin library before it deserializes the engine. The C++ runtime
does that itself: `runtime/CMakeLists.txt` builds `libtrtmc_qwen3_8_native_plugin.so` next to the
family library (option `TRTMC_QWEN3_8_NATIVE_PLUGIN`, on by default; skipped without libcuda or
the TensorRT and CUDA headers), and `plugin_helpers.cpp` loads it before the first engine. Engines
without the plugin do not need it.

## When the plugin is used

The prefill plugin is what makes the prefill engine dynamic: by default (`--prefill-engine auto`)
the build makes an engine that takes any token count from 1 to `--prefill-chunk-len` (default
1024) in one call, and the plugin reads the count at run time. A delta rule built from separate
TensorRT ops has a fixed number of blocks per graph, so it cannot follow a runtime count. The
build uses the static prefill engine (separate TensorRT ops) instead, and says why, when the
plugin cannot be used (fp32, MTP engines, no cuda-tile package or plugin build tools);
`--prefill-engine dynamic` fails in those cases and `--prefill-engine static` never uses the plugin.

Tile sizes are fixed: chunk 32 tokens, V tile 64 (fastest on RTX 5090).

## Interface

12 inputs (`qkv, z, a, b, conv_state, conv_w, conv_b, A, dt_bias, gamma, ssm_state, valid_len`),
3 outputs (`out`, `conv_state'`, `ssm_state'`). `valid_len` is int32, 1 <= valid_len <= T; `qkv`,
`z`, `a`, `b` and `out` have T rows. Activations and the conv state use the activation dtype;
weights and the recurrent state are fp32.

## Prefill chunks and padding

A prompt of N tokens runs as ceil(N / T) calls, carrying `conv_state` and `ssm_state` from one
call to the next. A dynamic engine takes up to its maximum T in one call; the runtime feeds longer
prompts in chunks of that maximum plus a shorter last chunk, and T is the real row count, so the
work follows the count.

A static engine has a fixed T. In its last call `valid_len` is the number of real tokens: the
delta rule runs only over the real tokens, the new conv state is the last four real inputs, and
output rows at or after `valid_len` are zero. This masks padding; the launch grids still cover T
rows, so the cost of a static call does not fall with `valid_len`.

## Notes on the cubins

- Every kernel needs the block size the tile compiler chose (128 or 256 threads). The builder
  reads it from each cubin and passes it to the plugin.
- Array arguments are declared with 16-byte alignment and stride divisibility
  (`base_addr_divisible_by`, `stride_divisible_by`). Without these hints the compiler cannot
  vectorize the accesses, and the cubins ran about 3x slower than `ct.launch`.

## Accuracy

Against an fp32 token-by-token reference: out error about 0.5% of the output range in bf16
(0.07% in fp16), state error about 1e-2 (bf16) and 1e-3 (fp16), conv state exact, at every
`valid_len` and for a chunked 300-token prompt. Prefill speed is in the pull request description.
