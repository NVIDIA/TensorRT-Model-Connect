# DeepSeek V3.2 sparse attention indexer

The component loads the pinned layer-zero projections, dequantizes FP8 blocks
with their stored inverse scales, and lowers sparse key selection to TensorRT.
The graph computes separate query and key rotary embeddings and excludes
future and masked rows before selecting keys.

From the repository root, run the checkpoint comparison with a local TensorRT
environment and Transformers 5.22.2.

```bash
python -m families.deepseek_v32.tests.components.verify \
  --checkpoint /path/to/a7e62ac04ecb2c0a54d736dc46601c5606cf10a6 \
  --output /path/to/local-results
```

The checkpoint directory must contain `config.json` and the pinned first
safetensors shard. The comparison checks the selected key set for four
queries over 2,113 positions. The short-prefix query verifies the validity
flags used when fewer than 2,048 keys can be selected. The command writes the
local plan, result, and replay inputs to the output directory. Full native
text generation also requires the remaining decoder layers and runtime integration.
