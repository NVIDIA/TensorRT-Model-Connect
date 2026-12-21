# DeepSeek V3.2

The family builds the full DeepSeek V3.2 checkpoint into a single-device
TensorRT text-generation bundle. The bundle retains the original FP8 tensors
and their block scales. Runtime dispatch reads the active expert weights from
the bundle and supplies decoded BF16 matrices to the engines.

The supported profile is greedy text continuation with a raw prompt. The
decoder preserves the compressed MLA and indexer caches, using sparse attention
once the valid context exceeds the checkpoint's configured top-k.

The official-checkpoint E2E compares native generated token IDs with a
layer-streamed Transformers oracle. The component comparison also exercises
sparse selection and value computation above the top-k threshold.
