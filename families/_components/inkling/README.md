# Inkling audio and image conditioning

The two conditioning graphs project audio mel codes and temporal image patches
to the language model width. The audio graph sums codebook vectors and applies
RMS normalization. The image graph folds time and space into the channel axis
before each learned projection and applies the checkpoint's normalization.

The component comparison requires Transformers 5.22.2 and a local TensorRT
environment. Use the pinned Inkling configuration and safetensors index. The
component downloader obtains the ten required tensors from that revision.

```bash
python -m families._components.inkling.checkpoint \
  --checkpoint /path/to/828496eeae4c243ff1a22f7f28ff83694f2f7bc9 \
  --output /path/to/local-weights
python -m families._components.inkling.verify \
  --checkpoint /path/to/828496eeae4c243ff1a22f7f28ff83694f2f7bc9 \
  --weights /path/to/local-weights/towers.safetensors \
  --wav /path/to/16khz-speech.wav --image /path/to/image.jpeg \
  --output /path/to/local-results
```

The comparison uses five seconds of audio and an eight-patch image input. It
compares native embeddings with the corresponding upstream model modules.
Full native multimodal generation also requires the partitioned text decoder.
