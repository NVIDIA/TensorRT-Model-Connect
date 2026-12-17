---
title: Deploy a Private PyTorch Model
description: Start with your engineer's working PyTorch model, have an agent write a Model Connect family, and deploy a tested directory on a GPU.
---

import Tabs from '@theme/Tabs';
import TabItem from '@theme/TabItem';
import PrivateModelFlow from '@site/src/components/PrivateModelFlow';

Your engineer has a working PyTorch model. To deploy it with Model Connect,
ask a coding agent to write a **family** — the code that builds your model
and handles requests. You build and test it on your GPU. The model can
stay inside your organization throughout.

<PrivateModelFlow />

The complete tutorial is in `examples/private_model/` in the repository.
**You'll deploy one directory**, `build-private/deploy/`. In this example,
the input `abca` produces `[3.5, 0.5]` in both PyTorch and the deployed
command. The target needs no copy of your team's Python project.

## 1. Get a working PyTorch example

Ask the engineer for three things before opening the coding agent.

- **A working inference script.** It should show how the application prepares
  a request, calls the model and interprets the result.
- **The matching checkpoint.** Keep the trained weights and configuration
  on your build machine. Record which version the script uses.
- **Known answers.** Get a few representative inputs, their PyTorch outputs
  and the accuracy criteria that count as a match.

**Already have these?** Run your engineer's script on one known input.
Once you reproduce the answer, [plan the integration](#2-ask-an-agent-to-write-the-family).
Or try every step first with the small text model below.

### Try the supplied model

Start in the root of a fresh, private Model Connect source checkout. Use
Bash in a Linux [source build environment](../../getting-started/source-build.md)
with one visible NVIDIA GPU, CUDA, TensorRT 11, PyTorch, NumPy, Safetensors
and pytest. We tested with the repository's root `Dockerfile` dependencies
and TensorRT 11.5.0.63. Keep this shell for the build and test steps.

The example includes the engineer's
[PyTorch script](@site/../examples/private_model/tiny.py)
and a [comparison script](@site/../examples/private_model/verify.py).
Copy them into your workspace and run the PyTorch script once.

```bash
mkdir -p build-private/model
cp examples/private_model/{tiny,verify}.py build-private/model/
python3 build-private/model/tiny.py build-private/checkpoint
```

You should see **`abca [3.5, 0.5]`**. The script also saves the configuration
and weights in `build-private/checkpoint/`. You now have the same three things
you would ask for from your engineer.

<details>
<summary>See the complete model and how it turns text into two numbers</summary>

```python
def make_model():
    model = torch.nn.Linear(3, 2)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[1.0, 2.0, -1.0], [-1.0, 0.0, 3.0]]))
        model.bias.copy_(torch.tensor([0.5, -0.5]))
    return model.eval()


def embed(model, text):
    counts = torch.tensor([[text.count(c) for c in "abc"]], dtype=torch.float32)
    return model(counts)[0].tolist()
```

The script counts lowercase `a`, `b` and `c`. For `abca` it gets `[2, 1, 1]`.
One linear layer multiplies those counts by the weights and adds the bias.

The script writes `config.json` with `"model_type": "private_abc"` and saves
the layer's `weight` and `bias` in `model.safetensors`. This file layout
belongs to the example. For another model, describe its actual checkpoint
format to the agent.

</details>

## 2. Ask an agent to write the family

Open a private copy of the **Model Connect repository** in a coding agent
approved for your source code. Give it access to the inference script from
step 1. Keep real weights outside the agent's accessible files. The agent
can work from the model definition, tensor names, shapes and types.

First have the agent check for an existing family. Only ask it to write
code if you need a new one.

<details>
<summary>How do I adapt the prompts for my team's model?</summary>

Suppose your engineer gave you `predict.py` and a checkpoint for a product
image classifier. Give the agent the approved source for `predict.py` and
the model it imports. Tell it how to resize the image, what the returned
class scores mean, and which result the engineer got for a sample image.

In the first message, replace `build-private/model/tiny.py` with your
script's path. Include the target GPU, input sizes and accuracy criteria.
Ask the agent to check the [model catalog](../../models-recipes/model-recipes.md)
and family support declarations.

In the second message, choose a unique name such as `product_classifier`.
Replace the linear layer, letter counting and `embed` instructions with
the operations, preprocessing and command from the approved plan.
Describe your actual weights format and the precision you want to test.

Ask the agent to write a comparison using your engineer's script and
checkpoint. Keep the expected answers and accuracy criteria fixed.
If the agent cannot find the skill, direct it to
`plugins/trtmc-agent-skills/skills/transform-model/SKILL.md`.

</details>

### First message — ask for a plan

Paste this into the agent's chat. For your own model, replace the path
with the approved inference script. Include a sample request and answer
if the script does not show them.

```text
My team has a working PyTorch model. I want to run it locally with
Model Connect and keep the weights private.

Read AGENTS.md, the transform-model skill and build-private/model/tiny.py.
Use the model source and Model Connect's interfaces only. Do not read
checkpoints, download files, use the sample solution or edit anything.

Explain in plain English what goes in and comes out. Which existing
Model Connect command can run it? Can we add one private family without
changing core? List the files you would create and how I can check the
result against PyTorch. Stop if the model does not fit an existing Task.
```

**Review the answer before writing code.** The agent should describe
the application's input and output. Model Connect calls this pairing a
**Task**. Here the application sends text and gets a vector back, so the
existing `embed` command fits. Counting letters is part of the family.

- **An existing family already supports your checkpoint.** Follow
  [Build a Bundle](../../user-guides/build-a-bundle.md) and that family's
  [recipe](../../models-recipes/model-recipes.md). You can skip code generation.
- **A new family fits an existing Task.** Continue with the second message.
  This is the path for the example.
- **No existing Task fits.** Ask the agent to identify the missing input or
  result. A new interface and application support require
  [additional work](../../extend/overview.md) before this route can work.

### Second message — generate the code

Use the same conversation so the agent retains its plan. The example uses
`private_abc` as the family name and `projection.plan` as the name of its
compiled TensorRT engine inside the bundle.

```text
Implement that plan as private_abc under families/private_abc/ only.
Use the checkpoint format in tiny.py. Read the saved weights at build
time. Build for one request at a time, FP32, TensorRT 11. Save the
engine as projection.plan in the bundle.

Use the existing embed command. Keep the text processing in C++ and run
the linear layer through the TensorRT backend. Reject unsupported options.
Do not hard-code the weights or invoke Python during inference.

Use the same privacy rules as before. Write the family files and stop.
Show me what changed and what to run next. I will build and test locally.
```

Check that the new code stays in `families/private_abc/`. The agent should
show how it reads the weights when building and how it handles a request
at runtime. Keep the family in your private repository. No upstream pull
request is needed.

<details>
<summary>Review the four reference files or run without an agent</summary>

Your agent may choose different C++ filenames or add tests. Compare the
responsibilities with these source files.

- [support.py.in](@site/../examples/private_model/private_abc/support.py.in)
  is a template for `support.py`. Set its model type to match the checkpoint
  so the builder can select the embedding Task.
- [model.py](@site/../examples/private_model/private_abc/model.py)
  reads the tensors, builds the TensorRT network and writes `projection.plan`.
- [runtime/CMakeLists.txt](@site/../examples/private_model/private_abc/runtime/CMakeLists.txt)
  tells CMake how to compile the family.
- [runtime/plugin.cpp](@site/../examples/private_model/private_abc/runtime/plugin.cpp)
  implements the text input, calls the TensorRT backend and returns the vector.

To use the tested implementation **instead of generating code**, run the
following in a checkout where `families/private_abc/` does not exist.

```bash
template=examples/private_model/private_abc
family=families/private_abc
mkdir "$family" &&
  cp -R "$template/model.py" "$template/runtime" "$family/" &&
  sed 's/@MODEL_TYPE@/private_abc/g' "$template/support.py.in" > "$family/support.py"
```

Keep private code and weights out of the example directory. The website
links directly to the synthetic example files.

</details>

## 3. Build the deployment directory

Use a Bash shell at the Model Connect repository root in your
[source build environment](../../getting-started/source-build.md#1-select-the-gpu-and-start-the-container).
Make the checkpoint available here. For the example, keep using the shell
from step 1.

### Compile the family

Use the Python builder from this checkout and select the visible GPU.
This example reads the checkpoint locally with Hugging Face Hub access
disabled.

```bash
export PYTHONPATH="$PWD/core/builder:$PWD"
export HF_HUB_OFFLINE=1
lab="$PWD/build-private"
sm=$(nvidia-smi -i 0 --query-gpu=compute_cap --format=csv,noheader | tr -d '.[:space:]')
```

Compile the Model Connect command, the GPU backend and your family.

```bash
cmake -S . -B "$lab/native" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="${sm}-real" \
  -DTRTMC_BUILD_FAMILIES=private_abc -DTRTMC_ENABLE_BYOK=OFF \
  -DTRTMC_BUILD_TESTS=OFF -DTRTMC_BUILD_EXAMPLES=OFF
cmake --build "$lab/native" --parallel 8 --target \
  trtmc trtmc_backend_trt trtmc_model_private_abc
```

**Check** that `build-private/native/` contains `trtmc` and
`libtrtmc_model_private_abc.so`. This shared library handles requests.

### Convert the weights

Build a **bundle**, the file that contains the compiled model and its
weights. Inspect it before trying inference.

```bash
python3 -m tensorrt_model_connect build "$lab/checkpoint" \
  --precision fp32 --output "$lab/abc.bundle"
"$lab/native/trtmc" inspect "$lab/abc.bundle"
```

**Check** for family `private_abc`, task `embedding`, backend `trt` and a
nonempty `projection.plan`. Model Connect found the family from the
checkpoint configuration. If discovery fails, check the model type in
`config.json` against `support.py`.

### Assemble the directory

Copy the runtime and the two files you built into one directory.
The bundle holds the compiled weights. The family library handles
requests. See [how the shared libraries fit together](../../architecture/overview.md#how-the-shared-libraries-fit-together)
for the dependencies.

```bash
mkdir -p "$lab/deploy"
cp "$lab/native"/{trtmc,libtrtmc_core.so,libtrtmc_runtime.so,libtrtmc_c.so.1} "$lab/deploy/"
cp "$lab/native"/{libtrtmc_backend_trt.so,libtrtmc_model_private_abc.so} "$lab/deploy/"
cp "$lab/abc.bundle" "$lab/deploy/"
```

<details>
<summary>What changes in the build commands for my own family?</summary>

Replace `private_abc` in the CMake family selection, target and library
name with your family ID. Pass your local checkpoint directory to the
builder and select the precision from your plan. Use your own bundle
name consistently in the build, copy and inference commands.

Include any additional assets or libraries your family uses. The seven-file
directory below is specific to this example.

</details>

## 4. Compare with PyTorch

**Would your engineer get the same answer?** Run each input twice. The
reference is the engineer's PyTorch model loaded from the original checkpoint.
The candidate is the compiled model in the directory you plan to deploy.
Use the same input and the same weights on both sides.

### Run the six comparisons

Stay in the build shell. The supplied
[pytest test](@site/../examples/private_model/compare.py)
runs both models and checks the output dimension, finite values and every
element. This small FP32 model should match exactly. The commands copy
the test into your family and run it on the GPU.

```bash
mkdir -p families/private_abc/tests
testfile=families/private_abc/tests/test_private_bundle_e2e.py
cp -i examples/private_model/compare.py "$testfile"
export PYTHONPATH="$lab/model:$PYTHONPATH"
export TRTMC_E2E_ARTIFACT_DIR="$lab/results"
python3 -m pytest -q "$testfile"
```

Expect **`6 passed`**. The test decides what counts as a match.
`tools.e2e_evidence` records the inputs, both outputs and the comparison.
It writes a separate `evidence.json` for each case under
`build-private/results/evidence/private_abc/`.

### Read the report

```bash
python3 -m tools.e2e_report "$lab/results" -o "$lab/results/report.html"
```

Open `build-private/results/report.html` in a browser. Look for
**6 reference checks passed**. Search for `repeated` to find the input
`abca`. In this report **Reference** means PyTorch and **Native** means
the deployed Model Connect command. The report displays recorded test
results. Generating HTML does not run either model.

<Tabs>
<TabItem value="pass" label="Matching weights">

Both models returned `[3.5, 0.5]`. All six inputs passed. This is the
`repeated` case from the local run.

![Passing report for abca. Native and Reference both contain 3.5 and 0.5.](@site/../examples/private_model/reports/results.jpg)

</TabItem>
<TabItem value="fail" label="Wrong weights">

We added 10 to the first bias in a **copy** of the checkpoint and rebuilt
the bundle. The first value changed from `3.5` to `13.5`. The second stayed
at `0.5`. The test caught the mismatch even though inference succeeded.

![Failed report for abca. The first Native value is 13.5 while the Reference value is 3.5.](@site/../examples/private_model/reports/mismatch.jpg)

</TabItem>
</Tabs>

If a check fails, stop before deployment. Confirm the checkpoint and bundle
versions first. Then compare preprocessing and weight mapping. If the report
only shows contract checks or unverified results, check whether the test
actually ran PyTorch and recorded the comparison.

<details>
<summary>Reproduce the failed report without changing the deployment</summary>

In the same shell, change one bias in a copy and build a second bundle.
The family library stays the same.

```bash
mkdir -p "$lab/alternate"
cp "$lab/checkpoint"/{config.json,model.safetensors} "$lab/alternate/"
python3 - <<'PY'
from safetensors.numpy import load_file, save_file
file = 'build-private/alternate/model.safetensors'
weights = load_file(file)
weights['bias'][0] += 10
save_file(weights, file)
PY
python3 -m tensorrt_model_connect build "$lab/alternate" --precision fp32 --output "$lab/v2.bundle"
"$lab/deploy/trtmc" embed "$lab/v2.bundle" --runtime-root "$lab/deploy" --text abca
```

The new bundle returns `[13.5, 0.5]`. Compare it against the original
PyTorch weights. The next command intentionally fails one test. Its two
environment variables apply only to that command.

```bash
ABC_BUNDLE="$lab/v2.bundle" TRTMC_E2E_ARTIFACT_DIR="$lab/mismatch" \
  python3 -m pytest -q "$testfile" -k repeated
```

Expect `1 failed, 5 deselected` and an absolute difference of 10.
Run this command separately after the failure.

```bash
python3 -m tools.e2e_report "$lab/mismatch" -o "$lab/mismatch/report.html"
```

Open `build-private/mismatch/report.html` and expand **Details** for
the failed assertion. Your original bundle and passing report are intact.

</details>

<details>
<summary>Run a quick comparison without creating a report</summary>

```bash
python3 "$lab/model/verify.py" "$lab"
```

```text
PASS 'a' -> [1.5, -1.5]
PASS 'b' -> [2.5, -0.5]
PASS 'c' -> [-0.5, 2.5]
PASS 'abca' -> [3.5, 0.5]
PASS 'xyz' -> [0.5, -0.5]
PASS 'A-b!cc' -> [0.5, 5.5]
```

The first three inputs isolate the columns of the weight matrix.
`xyz` isolates the bias. The mixed inputs check repeated letters,
case and punctuation.

</details>

<details>
<summary>Ask the agent to write the test for your own model</summary>

Use this message in the same conversation. Adapt the model paths, cases
and acceptance criteria to the ones agreed with your engineer. The example
requests a separate file so you can compare it with the supplied test.

```text
Add families/private_abc/tests/test_deployment_e2e.py. Use pytest and
the repository's tools.e2e_evidence. Compare my saved PyTorch checkpoint
in build-private/checkpoint with build-private/deploy/abc.bundle. Use
build-private/model/tiny.py for PyTorch and the deployed CLI for inference.

Run both on a, b, c, abca, xyz and A-b!cc. Check dimensions, finite
values and exact equality for this FP32 example. Parameterize by case_name,
record both outputs and the enforced comparison for tools.e2e_report.
Do not change the model, expected answers or thresholds. I will run it.
```

Test the generated file in a separate directory so its results stay
separate from the supplied test.

```bash
TRTMC_E2E_ARTIFACT_DIR="$lab/agent-results" \
  python3 -m pytest -q families/private_abc/tests/test_deployment_e2e.py
python3 -m tools.e2e_report "$lab/agent-results" -o "$lab/agent-results/report.html"
```

Keep reports inside your organization.
They can contain model inputs, outputs and failure traces.

</details>

<details>
<summary>Which metrics and tools should I use beyond this example?</summary>

Choose criteria before converting the model. For example, compare tensor
values with absolute and relative tolerances, vectors with cosine similarity
and relative L2 error, or deterministic generation with token IDs. For
task quality, use labeled examples and the metric your team already trusts,
such as top-1 accuracy, detection mAP or word error rate.

Use a family test when you have a local PyTorch script and a bundle.
The test supplies the two model calls and the pass criteria. There is no
generic command that can infer those from an arbitrary Python model.

For a model with a supported benchmark profile,
[AIPerf qualification](https://github.com/NVIDIA/TensorRT-Model-Connect/blob/main/apps/aiperf_qual/README.md)
can compare task quality and median call time on matched workloads. It
requires a catalog profile, a runnable reference and suitable benchmarks.
This example measures conversion agreement only.

</details>

## 5. Deploy on your GPU

**Move only `build-private/deploy/`** to a compatible machine in your
environment. Keep the directory private. It contains both the model weights
inside the bundle and executable code. Leave the original PyTorch project,
checkpoint and build tree on the build machine.

Open a shell **inside the copied directory**. To try it on the build
machine, run `cd build-private/deploy` in the same build environment.
Run the same request you checked in step 1.

```bash
./trtmc embed abc.bundle --runtime-root . --text abca
```

```json
{"dim":2,"values":[3.5,0.5]}
```

If you changed directories in the build shell, run `cd ../..` to return
to the repository root.

The two numbers match your engineer's result. The command uses the libraries
in the current directory, so your model runs without importing its PyTorch code.

<details>
<summary>Follow one request through the model</summary>

1. The application passes `abca` to the family's `IEmbedding::embed` method.
2. The family counts lowercase `a`, `b` and `c` and gets `[2, 1, 1]`.
3. The TensorRT backend runs the linear layer from `projection.plan` on the GPU.
4. The family returns `[3.5, 0.5]`. The CLI prints the values and dimension.

[Explore the interfaces](../../architecture/overview.md#what-depends-on-what)
to see what each component depends on.

</details>

<details>
<summary>Which files do I ship, and what must the target provide?</summary>

```text
deploy/
├── abc.bundle                       Compiled model and weights
├── libtrtmc_model_private_abc.so     Your family's request handling
├── trtmc                            Command-line application
├── libtrtmc_core.so                 Shared operations
├── libtrtmc_runtime.so              Model loader
├── libtrtmc_c.so.1                  C API used by the application
└── libtrtmc_backend_trt.so          TensorRT execution
```

Use a compatible GPU, operating system, CPU architecture, CUDA and TensorRT
libraries. Build the family and runtime from the same source revision.
The [C++ interface used here](../../api/cpp-api.md#migration-boundary)
can change between revisions.

We verified this example on Linux aarch64, GB300 (SM 103), CUDA 13.5,
TensorRT 11.5.0.63, Python 3.12 and PyTorch 2.12.0. A second offline
container on the same GPU ran the command with only this directory mounted.

</details>

## Check your understanding

<details>
<summary>When the engineer updates just the weights, what do I rebuild?</summary>

Rebuild the bundle from the new checkpoint. Keep the family library if
the operations, input and output formats and runtime version are unchanged.
Repeat [the comparison](#4-compare-with-pytorch) against the new checkpoint
before deployment.

</details>

<details>
<summary>Why does the command need the family library if I already have the bundle?</summary>

The family knows how to turn text into input tensors and how to return
the output. In your build shell at the repository root, point the command
at a directory with only the backend.
The last command should fail.

```bash
mkdir -p "$lab/backend-only"
cp "$lab/deploy/libtrtmc_backend_trt.so" "$lab/backend-only/"
"$lab/deploy/trtmc" embed "$lab/abc.bundle" --runtime-root "$lab/backend-only" --text abca
```

The error names the missing `libtrtmc_model_private_abc.so`. The loader
uses the same directory for both libraries.

</details>
