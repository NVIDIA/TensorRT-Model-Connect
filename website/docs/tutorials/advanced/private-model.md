---
title: Deploy a Private PyTorch Model
description: Give your agent a model path. See how it finds a family, builds a TensorRT bundle and checks the deployed result against PyTorch.
---

import PrivateModelFlow from '@site/src/components/PrivateModelFlow';

Open `TensorRT-Model-Connect/` as the project. Give the agent your model’s
location in chat. You can leave the model files where they are.

Use an agent authorized to read your model. If it must never see the weights,
[follow the source-only steps](#keep-the-weights-off-the-agent-machine) first.

## Start with a coding agent

**1. Enter the project folder.** In the terminal where you just ran
`git clone`, type the following. If you are already inside
`TensorRT-Model-Connect/`, run only the second line.

```bash
cd TensorRT-Model-Connect
ls AGENTS.md examples/private_model/README.md
```

If both paths appear, stay here. This is the **repository root**. The
agent reads `AGENTS.md` here. The tutorial files live in `examples/private_model/`.

**2. Start the agent on your GPU machine.** [Install Codex CLI](https://developers.openai.com/codex/cli/#getting-started)
if needed. In the same terminal, run this command and sign in if prompted.

```bash
codex
```

Using an editor instead? Choose **File → Open Folder**, select
`TensorRT-Model-Connect/` and start a new chat with your coding agent.

**3. Send this in the agent chat.** Replace `/model` with the full path to
your model folder and press **Enter**.

```text
Support the model in /model.
```

For example, if your engineer gave you `/models/vision`, send
`Support the model in /models/vision.` You can also use a cached
model ID, such as `Support distilbert/distilgpt2.`

The agent should identify the model, build it and compare it with PyTorch.
Look for a deployment folder, a runnable command and a comparison report.
If the checks pass, you can skip the manual steps below.

<details>
<summary>How do I find my model path and check the environment?</summary>

If your terminal cannot find `codex`, check the installation with
`codex --version` in a new terminal. Return to the repository root before
starting the agent.

Open a separate terminal in the model folder and run `pwd`. Copy the
printed path into your message. If the agent works inside a container,
use the path inside that container. For this example the folder should
contain `config.json` and `model.safetensors`.

For a full local run, the agent needs a Linux environment with an NVIDIA
GPU, TensorRT and the build dependencies listed in the
[ResNet-18 example](#deploy-resnet-18-step-by-step). Without GPU access
it can inspect or write code, but inference still needs verification.

</details>

## Deploy ResNet-18 step by step

To run the example yourself, open a **new terminal** in
`TensorRT-Model-Connect/`. Run the commands in order in one Bash session.
Use the pretrained [ResNet-18 checkpoint](https://huggingface.co/timm/resnet18.a1_in1k/tree/491b427b45c94c7fb0e78b5474cc919aff584bbf)
at `/model` or replace that path below. The source is in
`examples/private_model/`. All five inputs are in `examples/private_model/images/`.

<PrivateModelFlow />

<details>
<summary>Set up the machine and get the public example weights</summary>

Use one visible NVIDIA GPU, CUDA with `cuda-python`, TensorRT 11 with
Python bindings, CMake, Ninja, a C++17 compiler, nlohmann-json, PyTorch,
matching torchvision, Pillow, NumPy, Safetensors and pytest.
The GPU image recipes are `Dockerfile` for aarch64 and
`Dockerfile.dev.x86-gpu` for x86_64. The minimal images in
[Build from Source](../../getting-started/source-build.md) need a
matching torchvision package for this example.

If you need the public files, run this on a connected machine. Use the
printed snapshot directory in place of `/model`.

```bash
hf download timm/resnet18.a1_in1k config.json model.safetensors \
  --revision 491b427b45c94c7fb0e78b5474cc919aff584bbf
```

If transferring the files, follow any cache symlinks and use a path visible
inside the build environment. The example verifies the local weight digest.
Keep the run directory private. It contains a copy of the weights in
`checkpoint/`. Only `deploy/` is needed on the target.

</details>

### Identify the model

Run the [PyTorch reference](@site/../examples/private_model/reference.py)
first. It checks the weights, prepares five RGB images and saves the
expected answers. The car should be class **817** (sports car).

```bash
example="$PWD/examples/private_model"
lab=$(mktemp -d "$PWD/build-private.XXXXXXXX")
python3 "$example/reference.py" /model "$lab"
```

Look in `$lab/inputs/` for each PNG and its matching JSON. The reference
sets `model_type` to `private_resnet18` in the local copy under
`$lab/checkpoint/`. The original checkpoint stays unchanged.

### Reuse or implement a family

A **family** builds and runs a model. A **Task** describes the inputs and
results a caller can use. The agent can [look up the declarations and usage
examples](../../api/task-interfaces.md) in the repository. This example uses
`IImageClassification` to return class scores and a winning probability.

Create a separate `families/` in the working directory. This keeps your
checkout’s existing families untouched.

```bash
cp -r CMakeLists.txt cmake core apps third_party tools conftest.py pyproject.toml "$lab/"
mkdir "$lab/families"
cp families/__init__.py "$lab/families/"
cd "$lab"
```

Copy the supplied family where Python and CMake can find it. If an agent
wrote your family, [copy the reviewed files](#keep-the-weights-off-the-agent-machine)
in place of this block.

```bash
cp -r "$example/private_resnet18" families/
mv families/private_resnet18/support.py.in families/private_resnet18/support.py
```

<details>
<summary>Inspect the implementation</summary>

- [support.py.in](@site/../examples/private_model/private_resnet18/support.py.in)
  declares the model identity and classification Task.
- [model.py](@site/../examples/private_model/private_resnet18/model.py)
  loads the state dict and builds the residual blocks and classifier
  directly with the TensorRT Network API. The builder uses no ONNX conversion.
- [CMakeLists.txt](@site/../examples/private_model/private_resnet18/runtime/CMakeLists.txt)
  compiles the shared library.
- [plugin.cpp](@site/../examples/private_model/private_resnet18/runtime/plugin.cpp)
  normalizes interleaved RGB pixels, rearranges them into channels and
  returns the logits, winning class and its softmax probability.

The architecture guide explains [how the interfaces fit together](../../architecture/overview.md#what-depends-on-what).

</details>

<details>
<summary>What changes for text generation?</summary>

Ask the same way, using a cached ID.

```text
Support distilbert/distilgpt2.
```

For the [tested revision](https://huggingface.co/distilbert/distilgpt2/tree/2290a62682d06624634c1f46a6ad5be0f47f38aa),
the agent can reuse the `gpt2` family. Its test profile selects FP16,
the `text_continuation` Task and a 256-token context. An example request
from the deployment directory with the bundle named `distilgpt2.bundle` is

```bash
./trtmc run ./distilgpt2.bundle --runtime-root . \
  --prompt "Hello, I'm a language model" --max-new-tokens 12
```

For this greedy generation check, compare all seven prompt token IDs and
the next 12 IDs against PyTorch. The agent should report the first mismatch
and verify the context limit.

</details>

### Build the deployment

The [source check](@site/../examples/private_model/check_builder.py)
looks for direct TensorRT calls and common ONNX shortcuts. The build
command reads `checkpoint/` and writes the engine into `resnet18.bundle`.

```bash
python3 "$example/check_builder.py" families/private_resnet18
PYTHONPATH=core/builder python3 -m tensorrt_model_connect build checkpoint -o resnet18.bundle
```

**Compile the native runtime.** CMake builds the command-line program,
the TensorRT backend and the model library `libtrtmc_model_private_resnet18.so`.

```bash
cmake -S . -B native -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DTRTMC_BUILD_FAMILIES=private_resnet18 -DTRTMC_BUILD_TESTS=OFF -DTRTMC_ENABLE_BYOK=OFF
cmake --build native -j 8 --target trtmc trtmc_backend_trt trtmc_model_private_resnet18
```

**Run one image.** Put the bundle, executable and shared libraries
together in `deploy/`. This is everything you need to copy to the target.

```bash
mkdir deploy
cp resnet18.bundle native/trtmc native/libtrtmc_core.so native/libtrtmc_runtime.so \
  native/libtrtmc_c.so.1 native/libtrtmc_backend_trt.so \
  native/libtrtmc_model_private_resnet18.so deploy/
deploy/trtmc classify deploy/resnet18.bundle --runtime-root deploy --image inputs/car.png
```

The JSON ends with `top_class` **817** and `top_score` near **0.696**.
It also contains all 1,000 class scores. Timing messages go to stderr.

### Compare with PyTorch

The [comparison test](@site/../examples/private_model/compare.py) calls the
deployed CLI for each PNG. Put it under the family so the repository's
pytest plugin records each comparison. Then generate the HTML report.

```bash
cp "$example/compare.py" families/private_resnet18/
TRTMC_E2E_ARTIFACT_DIR=results python3 -m pytest -q families/private_resnet18/compare.py
python3 -m tools.e2e_report results -o results/report.html
```

Expect **5 passed**. Open `$lab/results/report.html` and look for
**5 reference checks passed**. **Reference** is PyTorch and **Native** is
the CLI. The test checks all 5,000 logits, the five winning classes and
their probabilities. The FP32 tolerances are `atol=1e-4` and `rtol=1e-5`.

<details>
<summary>See the report and try a deliberately wrong image</summary>

![Matching PyTorch and native outputs](@site/../examples/private_model/reports/results.jpg)

Substitute the lighthouse for the car and keep the original PyTorch
answer. The following pytest command **should fail**. Run the last
command even after that failure to create the separate report.

```bash
mkdir mismatch
cp inputs/lighthouse.png mismatch/car.png
RESNET18_INPUTS=mismatch TRTMC_E2E_ARTIFACT_DIR=mismatch \
  python3 -m pytest -q families/private_resnet18/compare.py -k car
python3 -m tools.e2e_report mismatch -o mismatch/report.html
```

Open `$lab/mismatch/report.html` and expand **Details**. Look for
`Expected class 817, got 437`. A skipped test, a crash or a missing
library does not demonstrate that the comparison caught the wrong image.

![A swapped image fails the check](@site/../examples/private_model/reports/mismatch.jpg)

</details>

### Run on the target

Try a copy in a separate directory first. It needs just the deployment
files and a prepared 224 × 224 RGB image.

```bash
mkdir target
cp -r deploy target/
cp inputs/car.png target/
cd target/deploy
./trtmc classify resnet18.bundle --runtime-root . --image ../car.png
```

Expect the same class and probability. On another machine, check GPU,
CPU architecture, driver, CUDA and TensorRT compatibility. Keep the
bundle and reports private.

## Keep the weights off the agent machine

Use a **clean copy of the full Model Connect repository** in an isolated
environment. Give the agent the same public code revision used for your
build. It needs the interface declarations, family examples and tests.
Keep your private checkout, weights, build outputs and evaluation data on
the trusted machine.

**1. Share only approved model source.** Review the inference file for
secrets and embedded data. In this example the agent can read it at
`/approved/inference.py`. Restrict filesystem and network access separately.

**2. Open the repository root** in that environment, just as in
[Start with a coding agent](#start-with-a-coding-agent). Keep the full
`core/`, `families/` and `website/docs/` directories available. Send one
sentence in the agent chat.

```text
Support the model in /approved/inference.py from source only.
```

The agent can look up [Task declarations and examples](../../api/task-interfaces.md)
in the checkout. Expect source code or a patch and instructions for checking
it locally. The agent can explain any gaps it finds. Only a run on the
trusted machine can verify the result.

**3. Review and test the returned code.** To practice without transferring
any files, use `examples/private_model/reference.py` in the prompt. The
repository already includes the matching ResNet-18 family. Follow
[the local example](#deploy-resnet-18-step-by-step) on the trusted machine.

If you received a new `private_resnet18/` with its own `support.py`, put
the reviewed directory in `/approved-return/` on the trusted machine.
After `cd "$lab"`, replace the supplied family copy and rename commands
with this one.

```bash
cp -r /approved-return/private_resnet18 families/
```

Continue with [the build and comparison](#build-the-deployment). For a
different model, use that model's own inputs, preprocessing and reference
checks.

## When does the agent need more information?

- **No checkpoint or approved source is available.** Supply its local
  path, cached revision or an inference script.
- **The model has several possible outputs.** Give one input and the
  expected result, such as a sentence vector or a classification score.
- **The required behavior has no Task.** The agent should explain the
  missing interface before changing shared code.

If the agent misses the repository instructions, point it to `AGENTS.md`
at the repository root and the `transform-model` skill under
`plugins/trtmc-agent-skills/skills/`.
