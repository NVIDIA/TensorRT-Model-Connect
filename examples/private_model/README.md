# Deploy a private PyTorch model

Turn a working PyTorch model into a directory you can run on a GPU without
the original Python project. This example uses a linear layer that maps the
counts of lowercase `a`, `b` and `c` to two numbers. The model and weights
are synthetic. No checkpoint download or website build is needed.

Use a **fresh, private checkout**. Run all commands in one Bash shell at
the **repository root**. Start with the [source build environment](../../website/docs/getting-started/source-build.md)
on Linux with one visible GPU, CUDA, TensorRT 11, CMake, Ninja, PyTorch,
NumPy, Safetensors and pytest. The example was tested on GB300 with
CUDA 13.5, TensorRT 11.5.0.63 and Python 3.12.

## 1. Start with a known PyTorch result

```bash
mkdir -p build-private/model
cp examples/private_model/{tiny,verify}.py build-private/model/
python3 build-private/model/tiny.py build-private/checkpoint
```

[tiny.py](tiny.py) prints `abca [3.5, 0.5]` and saves `config.json` and
`model.safetensors` under `build-private/checkpoint/`. For your own model,
ask your engineer for the inference code, its matching checkpoint and
representative inputs with expected outputs. Keep real data and build
artifacts out of public repositories.

## 2. Create one family

A family owns the Python builder and the C++ code that handles requests.
Choose **one** of the following paths.

### Use the supplied example

Install the [reference family](private_abc/) into the checkout.
The template sets the model type to match the checkpoint from step 1.
If the family already exists, inspect it before proceeding.

```bash
template=examples/private_model/private_abc
family=families/private_abc
mkdir "$family" &&
  cp -R "$template/model.py" "$template/runtime" "$family/" &&
  sed 's/@MODEL_TYPE@/private_abc/g' "$template/support.py.in" > "$family/support.py"
```

### Or have an agent implement the family

Open the repository root in an agent approved for your source code.
Give it the model definition and the input and output examples. Keep
private weights outside its accessible files. Ask for a plan first.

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

For this model, text in and a vector out match the existing `embedding`
Task. If an existing family already fits your model, use its build recipe.
If no Task fits, identify the missing operation before writing code.
For this example, continue in the same conversation.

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

Review the generated files. [support.py.in](private_abc/support.py.in)
shows how the family recognizes a checkpoint. [model.py](private_abc/model.py)
reads the weights and builds the TensorRT plan. [CMakeLists.txt](private_abc/runtime/CMakeLists.txt)
builds the [native implementation](private_abc/runtime/plugin.cpp).
The shared core stays unchanged.

## 3. Build and assemble the deployment directory

```bash
export PYTHONPATH="$PWD/core/builder:$PWD"
export HF_HUB_OFFLINE=1
lab="$PWD/build-private"
sm=$(nvidia-smi -i 0 --query-gpu=compute_cap --format=csv,noheader | tr -d '.[:space:]')
```

Compile the CLI, backend and family library.

```bash
cmake -S . -B "$lab/native" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="${sm}-real" \
  -DTRTMC_BUILD_FAMILIES=private_abc -DTRTMC_ENABLE_BYOK=OFF \
  -DTRTMC_BUILD_TESTS=OFF -DTRTMC_BUILD_EXAMPLES=OFF
cmake --build "$lab/native" --parallel 8 --target \
  trtmc trtmc_backend_trt trtmc_model_private_abc
```

Convert the checkpoint and inspect the bundle.

```bash
python3 -m tensorrt_model_connect build "$lab/checkpoint" \
  --precision fp32 --output "$lab/abc.bundle"
"$lab/native/trtmc" inspect "$lab/abc.bundle"
```

Check for `private_abc`, `embedding`, `trt` and a nonempty `projection.plan`.
Copy the matching runtime libraries and both model-specific files.

```bash
mkdir -p "$lab/deploy"
cp "$lab/native"/{trtmc,libtrtmc_core.so,libtrtmc_runtime.so,libtrtmc_c.so.1} "$lab/deploy/"
cp "$lab/native"/{libtrtmc_backend_trt.so,libtrtmc_model_private_abc.so} "$lab/deploy/"
cp "$lab/abc.bundle" "$lab/deploy/"
```

## 4. Compare the deployment with PyTorch

Run [compare.py](compare.py) as a family test. It compares the deployed
command against the saved PyTorch checkpoint on six inputs. This small
FP32 model must match exactly. Choose criteria appropriate to your own
model before conversion.

```bash
mkdir -p families/private_abc/tests
testfile=families/private_abc/tests/test_private_bundle_e2e.py
cp -i examples/private_model/compare.py "$testfile"
export PYTHONPATH="$lab/model:$PYTHONPATH"
export TRTMC_E2E_ARTIFACT_DIR="$lab/results"
python3 -m pytest -q "$testfile"
```

Expect `6 passed`. Generate the report from the recorded comparisons.

```bash
python3 -m tools.e2e_report "$lab/results" -o "$lab/results/report.html"
```

Open `build-private/results/report.html`. Look for **6 reference checks
passed**. Search for `repeated` to compare the deployed result (Native)
with PyTorch (Reference) for `abca`.

![The two outputs match for abca](reports/results.jpg)

The [quick check](verify.py) also works without a report.

```bash
python3 "$lab/model/verify.py" "$lab"
```

<details>
<summary>Check that the test catches a wrong bundle</summary>

Change the first bias by 10 in a separate copy of the weights.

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

The following test should fail. For `abca`, the first value is `13.5`
instead of `3.5`. The deployed bundle stays unchanged.

```bash
ABC_BUNDLE="$lab/v2.bundle" TRTMC_E2E_ARTIFACT_DIR="$lab/mismatch" \
  python3 -m pytest -q "$testfile" -k repeated
```

After the expected failure, create a separate report.

```bash
python3 -m tools.e2e_report "$lab/mismatch" -o "$lab/mismatch/report.html"
```

![The first component differs by 10 after changing the bias](reports/mismatch.jpg)

</details>

## 5. Run on a deployment machine

Copy only `build-private/deploy/` to a compatible GPU environment with
matching CUDA and TensorRT libraries. Protect the bundle and the shared
library. For a local trial, run `cd build-private/deploy` in the build shell.
From inside the deployment directory, run the original request.

```bash
./trtmc embed abc.bundle --runtime-root . --text abca
```

```json
{"dim":2,"values":[3.5,0.5]}
```

The deployed result matches step 1. Rebuild the bundle and repeat the
comparison when you update weights. Rebuild the family together with the
runtime when changing interface revisions.

See the [interactive tutorial](https://nvidia.github.io/TensorRT-Model-Connect/tutorials/advanced/private-model)
for writing tests with an agent and adapting the example to your model.
