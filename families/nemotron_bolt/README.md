# Nemotron Bolt-74B

The `nemotron_bolt` family builds the prepared [Bolt-74B-A9B-24GB target](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB) for text, RGB images and timestamped video. Bolt uses a Puzzle decoder and a RADIO vision encoder. It is not the Nemotron Nano Omni family and does not accept audio. The optional [LiLiCorr companion](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-LiLiCorr) is a draft, not a standalone model.

## Build

Build on the machine where inference will run. Set `TARGET` and `DRAFT` to the corresponding local checkpoint directories. BF16 selects model compute; it does **not** replace the target's prepared IQ2, Q8 and NVFP4 weights with a BF16 checkpoint.

```sh
trtmc nemotron_bolt build "$TARGET" --task vision_language_generation \
  --precision bf16 --max-sequence-length 8192 -o bolt.bundle

trtmc nemotron_bolt build "$TARGET" --task vision_language_generation \
  --precision bf16 --max-sequence-length 8192 \
  --execution-variant lilicorr --companion "draft=$DRAFT" -o bolt-lilicorr.bundle
```

Use `--task text_generation` when no visual encoder is needed. Both recipes use one device and one request at a time. The context limit includes the rendered prompt, visual tokens and requested output.

## How the backend is selected

- Optional Edge offload requires the checkpoint-direct Python builder to match the Edge C++ SDK linked into Model Connect. The default SDK is 0.12.0; to build with 0.12.1 during migration, configure Model Connect with `-DTRTMC_EDGELLM_RELEASE=0.12.1`. A bundle built with either release requires that same release to run. When the builder is in a separate Python environment, pass `--edge-builder-python /absolute/path/to/python`. A Python wheel alone does not supply Model Connect's linked C++ SDK.
- For vision bundles, the Edge visual profile uses the prompt token limit, with a minimum of 1024 visual tokens. The prepared checkpoint uses 256 tokens per two-frame group before pruning: the 4096-token input profile can process up to 16 groups (32 frames). The rendered prompt and generated output must still fit the language engine.
- The Edge LiLiCorr route targets SM120. Other devices use the native implementation for this pair. If Edge preparation is attempted and fails, the builder warns and retries the same request with native TensorRT. It does not silently change the precision, drop the draft, or switch runtimes after an inference error.
- The native implementation constructs TensorRT graphs using the Python API. C++ owns tokenization, visual preprocessing, decoding and speculative verification. A LiLiCorr bundle includes the target-feature projection, five proposal layers, vocabulary projection and learned candidate lattice. Accepted tokens update the target state; rejected proposals do not.
- For native builds, install the dependencies in this family's `requirements.txt`. Build storage must accommodate staged sections **and** the final bundle. Edge bundles also need temporary space at inference to extract the plans and their external weights.

## Validation boundary

The ordinary and LiLiCorr builds ran through both native and Edge. All four returned the exact first ten primes; the two seeded requests on each paired route produced identical token IDs. Premerge checks the ordinary prime-list request, not visual accuracy.

The nightly media and LiLiCorr cases require `giant panda` for the still image and `red panda, giant panda` in that order for the video. The image prompt asks for the full two-word common name without naming either animal. The video uses eight red-panda frames followed by eight giant-panda frames at one frame per second. Bolt groups frames in pairs: with four frames and the checkpoint's 70% pruning rate, the first pair consumes the entire visual-token budget. The second animal is then absent from the decoder's input.

On the original inputs, the [official checkpoint and Model Connect](https://github.com/NVIDIA/TensorRT-Model-Connect/issues/2824) both answered `Panda` and `red panda, cat`. On the revised inputs, the official checkpoint and both native Model Connect builds gave the two exact labels. Substituting a red panda for the still image gave `Red panda` on the official checkpoint and the ordinary native bundle. With Edge 0.12.1 on SM120, ordinary and LiLiCorr generation both passed the unchanged text, still-image and sixteen-frame video checks. The portable native route passed the same checks on SM86. Both paired runs repeated their sampled token IDs with the same seed. These checks exercise the named fixtures, not general visual accuracy.

## Third-party material

Native builds use `gguf==0.19.0` to decode the IQ2 magnitude table; the native bundle includes its MIT notice. No checkpoint weights ship with Model Connect. The published target and companion each identify [OpenMDW-1.1](https://openmdw.ai/license/1-1/) in their model cards. A generated bundle includes the model license and any LICENSE, NOTICE and model card found in the supplied target and draft directories. Keep terms and notices with model-derived assets when redistributing.
