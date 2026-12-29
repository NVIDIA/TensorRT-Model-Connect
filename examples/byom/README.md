# Offline Bring-Your-Own-Model (BYOM) Example

Standalone out-of-tree `private_forecast` example (Python builder, native C++
plugin, pure-native SDK app, and NumPy verifier) targeting an installed
`tensorrt_model_connect` wheel or CMake install prefix (`sdk` + `runtime`).
See the [BYOM guide](../../website/docs/extend/bring-your-own-model.md) for
prerequisites, architecture boundaries, and wheel setup details.

## Quick Start

Set `$TRTMC_PREFIX` to your installed `tensorrt_model_connect` package
directory or CMake install prefix, then run from a standalone copy of this
directory:

```bash
python3 reference/generate_fixtures.py --output-dir ./fixtures

mkdir -p ./out
HF_HUB_CACHE="$(mktemp -d)" HF_HUB_OFFLINE=1 \
  python3 -m tensorrt_model_connect build ./fixtures/checkpoint \
  --family-dir ./private_forecast --precision fp32 -o ./out/private.bundle
"$TRTMC_PREFIX/bin/trtmc" inspect ./out/private.bundle

cmake -S . -B ./build -DCMAKE_PREFIX_PATH="$TRTMC_PREFIX" -DBYOM_DEPLOY_DIR="$PWD/deploy"
cmake --build ./build --target stage_runtime

./deploy/bin/forecast_app \
  --bundle ./out/private.bundle \
  --input ./fixtures/input.f32 \
  --output ./out/forecast.json \
  --runtime-root ./deploy/lib

python3 reference/verify_output.py \
  --checkpoint ./fixtures/checkpoint \
  --input ./fixtures/input.f32 \
  --actual ./out/forecast.json
```
