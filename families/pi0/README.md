# LeRobot Pi 0

This family runs LeRobot's original Pi 0 flow policy through the
`images_state_text_to_action_chunk` Task. It supports the legacy
[lerobot/pi0_old checkpoint](https://huggingface.co/lerobot/pi0_old/tree/e4ed526af508e58f6008b29e9e48f1098278fdb5)
and uses the checkpoint's saved camera order and processor settings. The
`lerobot/pi0` Hub URL redirects to this checkpoint.

The default build stores the matmul weights in FP16 and runs the matmuls and
attention products in FP16. Norms, softmax, rotary angles, the residual stream and
every engine input and output stay float32. `--precision fp32` and `--precision bf16`
are also accepted.

One engine encodes the images and instruction into the prefix cache. A second
engine takes the 32-wide padded state, cache, current action sample, and Euler
step index. The runtime executes ten denoising steps.

| Contract | Value |
|---|---|
| Target | TensorRT, one device, batch size one, FP16 matmuls by default |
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
trtmc build /path/to/checkpoint --family pi0 -o pi0.bundle
```

With TensorRT 11.5, one request (prefix and ten denoising steps, native runtime) takes
41 ms on B200 and 39 ms on B300 in FP16, against 144 and 132 ms in FP32. The bundle
shrinks from 11.7 to 5.8 GiB. On the recorded Koch observation the FP16 action chunk
has relative L2 0.013 to 0.035 and max abs 0.007 to 0.020 against the FP32 LeRobot
reference (FP32: below 1e-5).

The family test builds FP32 and FP16 bundles and compares the full action chunk with the
independent FP32 LeRobot reference on a recorded Koch observation, using identical starting
noise, images, state, and instruction. See [ASSET_LICENSES.md](../../ASSET_LICENSES.md)
for frame provenance.

## Quantization

Only unquantized builds are supported. FP8 is not added: a speed probe with TensorRT 11.5
that ran every projection of the Gemma decoder and the action expert as an FP8 W8A8 GEMM
(the SigLIP tower stayed fp16), with one placeholder activation scale, made one request
only 1.06x faster on B300 (38.7 -> 36.6 ms) and about 1.1x on B200, although the engines
themselves ran 1.15x (B300) to 1.2x (B200) faster: prefix 5.3 -> 4.3 ms and one denoising
step 1.04 -> 0.93 ms on B300. Most of a request is spent outside the two engines. The
bundle would shrink from 5.8 to 3.8 GiB. A usable recipe needs activation
scales calibrated on many robot observations, and the family has one recorded
observation; with the placeholder scale the action chunk is far from the reference
(relative L2 0.36 to 0.41), so the probe gives no quality estimate. No FP8 or NVFP4
checkpoint of `lerobot/pi0_old` is published. NVFP4 was not tried.
