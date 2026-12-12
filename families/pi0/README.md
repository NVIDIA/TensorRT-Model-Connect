# LeRobot Pi 0

This family runs LeRobot's original Pi 0 flow policy through the
`images_state_text_to_action_chunk` Task. It supports the legacy
[lerobot/pi0_old checkpoint](https://huggingface.co/lerobot/pi0_old/tree/e4ed526af508e58f6008b29e9e48f1098278fdb5)
and uses the checkpoint's saved camera order and processor settings. The
`lerobot/pi0` Hub URL redirects to this checkpoint.

The TensorRT build uses float32 throughout.
One engine encodes the images and instruction into the prefix cache. A second
engine takes the 32-wide padded state, cache, current action sample, and Euler
step index. The runtime executes ten denoising steps.

| Contract | Value |
|---|---|
| Target | TensorRT, one device, batch size one, FP32 profile |
| Images | One or more configured cameras, contiguous RGB, 480 × 640 |
| State | Six finite values in checkpoint policy coordinates |
| Instruction | Text padded or truncated to 48 tokens after adding a terminal newline |
| Output | A 50 × 6 float32 action matrix in checkpoint policy coordinates |

The saved normalization processors have no statistics. Values pass through
them, as they do in the pinned LeRobot pipeline. Configurations with saved
statistics or additional action transforms require separate qualification.

Stage the public [PaliGemma tokenizer](https://storage.googleapis.com/big_vision/paligemma_tokenizer.model?generation=1711547605575873)
as `tokenizer.model` in the local checkpoint directory. The checkpoint card
identifies Apache-2.0. The tokenizer comes from PaliGemma and retains its
[source terms](https://ai.google.dev/gemma/terms).

```bash
trtmc build /path/to/checkpoint --family pi0 --precision fp32 -o pi0.bundle
```

The family test compares the full action chunk with the independent FP32
LeRobot reference on a recorded Koch observation, using identical starting
noise, images, state, and instruction. See [ASSET_LICENSES.md](../../ASSET_LICENSES.md)
for frame provenance.
