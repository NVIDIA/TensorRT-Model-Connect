---
title: Nemotron Bolt-74B
---

import Link from '@docusaurus/Link';

# Nemotron Bolt-74B

<Link to="/models-recipes/model-recipes/families/nemotron-bolt">Nemotron Bolt-74B model reference</Link>

Use the `nemotron_bolt` family for the prepared Bolt-74B target. It supports text and has image and timestamped video interfaces. It does not provide an audio interface. Select ordinary generation by omitting `--execution-variant`; for speculative generation, pass both `--execution-variant lilicorr` and `--companion draft=LOCAL_DIR`.

Build an ordinary bundle from the local prepared target, then run the installed CLI:

```sh
trtmc nemotron_bolt build "$TARGET" --precision bf16 --task vision_language_generation \
  --max-sequence-length 8192 --edge-builder-python "$EDGE_PYTHON" -o bolt.bundle
trtmc run bolt.bundle --prompt 'List the first ten prime numbers, separated by commas.' \
  --use-chat-template true --enable-thinking false --temperature 0 --top-k 1 \
  --top-p 1 --max-new-tokens 96
```

Set `EDGE_PYTHON` to the absolute path of the builder interpreter matching the linked Edge SDK. New Edge-enabled builds use 0.12.1 by default; use the matching 0.12.1 builder. The runner returns JSON; read its `text` field for the generated answer. The Edge 0.12.1 route on SM120 returned the exact ten primes, named the giant panda in the still image, and named both animals in order in the sixteen-frame video. Ordinary and LiLiCorr generation passed these checks, as did the native TensorRT route on SM86.

See the [family recipe](https://github.com/NVIDIA/TensorRT-Model-Connect/blob/main/families/nemotron_bolt/README.md) for exact checkpoints, build commands, SDK discovery and the scope of the media checks.
