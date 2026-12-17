---
title: Deploy a Private PyTorch Model
description: Build a ResNet-18 family in your checkout, compare 5000 ImageNet logits with PyTorch and run the classifier on a GPU without the Python project.
---

import Tabs from '@theme/Tabs';
import TabItem from '@theme/TabItem';
import PrivateModelFlow from '@site/src/components/PrivateModelFlow';

Your engineer has a working PyTorch classifier. You want to run it on a GPU
without sending the weights outside your organization. In this tutorial
you'll use **pretrained ResNet-18** and five images to practice that handoff.

<PrivateModelFlow />

**Your deliverable** is a directory containing the compiled model and the
native command that runs it. You'll check all 5,000 output scores against
PyTorch before moving it to the target. The complete example lives in
`examples/private_model/` in the repository.

## 1. Get a working PyTorch example

Ask your engineer for a working inference script, its checkpoint and a few
known input and output pairs. Agree on how close the answers must be.
For this exercise we supply the [PyTorch script](@site/../examples/private_model/reference.py)
and use five images already in the repository.

### Prepare the environment

Use a fresh private checkout and Bash at the repository root with one
visible GPU. Use a Linux environment with CUDA, TensorRT 11 including its
ONNX parser, CMake, Ninja, a C++17 compiler, nlohmann-json, PyTorch, matching
torchvision, ONNX, Pillow, NumPy, Safetensors and pytest. The root
`Dockerfile` provides the tested dependencies. The prepare command below
checks the Python dependencies and sets a fallback `USER` for containers
running under an unmapped numeric user ID.

### Get the checkpoint

Point `RESNET18_DIR` at the directory containing `config.json` and
`model.safetensors` from the
[pinned timm/resnet18.a1_in1k snapshot](https://huggingface.co/timm/resnet18.a1_in1k/tree/491b427b45c94c7fb0e78b5474cc919aff584bbf).
If the files are already mounted at `/model`, use `export RESNET18_DIR=/model`.

<details>
<summary>Download the two public files with the Hugging Face CLI</summary>

```bash
hf download timm/resnet18.a1_in1k config.json model.safetensors \
  --revision 491b427b45c94c7fb0e78b5474cc919aff584bbf
```

Set `RESNET18_DIR` to the printed snapshot directory as seen by the build
shell. Follow any cache symlinks if you copy the files to an offline machine.
Keep the checkpoint outside the repository. All remaining steps run offline.

</details>

### Save the PyTorch answers

```bash
bash examples/private_model/run.sh prepare "$RESNET18_DIR"
```

Expect **`car 817 sports car`** for the car image. This is a prediction,
not a ground-truth label. The script verifies the weight digest, loads the
trained tensors, resizes and crops the five images to 224 × 224 RGB PNGs,
and saves one JSON answer per image. Look in `build-private-resnet18/inputs/`.

<details>
<summary>Why does the example make a copy of the checkpoint?</summary>

The original timm configuration has an architecture name but no
`model_type`. The helper adds `model_type=private_resnet18` to the
**copy** under `build-private-resnet18/checkpoint/`. It copies the weights
unchanged. The new identity lets your family recognize exactly the local
model you intend to deploy.

</details>

## 2. Ask an agent to write the family

A **family** teaches Model Connect how to build a model and handle its
requests. Here the request is an image and the result is a vector of
class scores. Model Connect already exposes this operation as
`classification` through the `classify` command.

Choose **one** way to create `families/private_resnet18/`. Both use
the same PyTorch answers and the same acceptance criteria.

<Tabs>
<TabItem value="agent" label="Generate with an agent">

Give the agent a **separate workspace**. The build checkout now contains
weights, inputs and answers, even if Git ignores them. In the build shell,
prepare a directory containing only this guide and the inference script.

```bash
kit=$(mktemp -d)
mkdir -p "$kit/examples/private_model" "$kit/families"
cp examples/private_model/{README.md,reference.py} "$kit/examples/private_model/"
echo "$kit"
```

Allow the agent to access only the printed directory. Open it as the
workspace root and send the prompt below. The README in that directory
contains the interface notes. For a private project, share only approved
code and the tensor schema. Keep the original checkpoint and the entire
build checkout outside the agent's environment.

```text
Read examples/private_model/reference.py and the interface notes in the
tutorial. Implement only families/private_resnet18/.
Use support.py to match model_type private_resnet18 and default to classification,
FP32. Implement build(request, writer) in model.py. Load the local safetensors
strictly into torchvision ResNet-18. Export ONNX in memory (opset 17,
dynamo=False) and use the TensorRT 11 ONNX parser with TF32 off.
Write a trt bundle with resnet18.plan. The engine maps float32 pixels
[1,3,224,224] to float32 logits [1,1000]. Use batch 1.

Add runtime/CMakeLists.txt and runtime/plugin.cpp. Build trtmc_model_private_resnet18
as a shared library in the build root, linked to trtmc_core with $ORIGIN RPATH.
Export trtmc_create_family(const trtmc::FamilyContext&). Use context.reader
to read the plan and context.backend to create the module.
Implement trtmc::IImageClassification. Its classify(const float* pixels,
int32_t height, int32_t width) method receives interleaved RGB in [0,1].
Require 224x224. Normalize RGB by (x - mean) / std. Check the checkpoint's
pretrained_cfg at build time against mean [0.485, 0.456, 0.406] and std
[0.229, 0.224, 0.225]. Transpose HWC to CHW and call the engine.
Return trtmc::ClassificationResult with all logits,
top_class (argmax) and top_score (winning softmax probability).

Leave the original checkpoint, core, reference and tests unchanged.
Do not download, publish or run anything. I will build and test locally.
```

<details>
<summary>Interface notes for the agent</summary>

Supply these notes along with the prompt. The agent can implement the
family without looking at the reference solution.

- `support.py` imports `family_support` from
  `tensorrt_model_connect.model_support` and defines
  `describe = family_support(model_types=("private_resnet18",), tasks=("classification",), default_task="classification", default_precision="fp32")`.
- In `model.py`, read `request.model_dir / "model.safetensors"` and reject
  incompatible settings. This run uses `request.family="private_resnet18"`,
  `request.task="classification"`, `request.precision="fp32"`,
  `request.backend="trt"` and `request.max_batch_size=1`. Call `writer.set_header(family=request.family, task=request.task, backend=request.backend)`
  and `writer.add_bytes("resnet18.plan", bytes(plan))`. Core finishes the bundle.
- In `runtime/CMakeLists.txt`, use `add_library(trtmc_model_private_resnet18 SHARED plugin.cpp)`,
  link `trtmc_core`, set `LIBRARY_OUTPUT_DIRECTORY` to `"${CMAKE_BINARY_DIR}"`
  and set `BUILD_RPATH` and `INSTALL_RPATH` to `"$ORIGIN"`.
- Include `trtmc/runtime/family_factory.h` and `trtmc/runtime/trt_backend.h`.
  Export `extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context)`.
  Read `auto plan = context.reader.read_section("resnet18.plan");` and
  `auto module = context.backend.create_module(plan.data(), plan.size(), {});`.
  Move the `std::unique_ptr<trtmc::ITrtModule>` into the returned classifier.
- Override `trtmc::ClassificationResult classify(const float*, std::int32_t, std::int32_t)`.
  Keep the normalized CHW vector alive during the call. Wrap it as
  `trtmc::Tensor input{data.data(), {1, 3, 224, 224}, trtmc::DType::kFloat32};`.
  Use `auto outputs = module->forward({{"pixels", input}});` and
  `outputs.at("logits")`. This call returns host-readable output. Check
  the returned tensor's `shape`, `dtype` and `data` fields. Copy all 1,000 floats into the `result.logits` vector before
  the next call.

</details>

After review, copy the generated directory back from the isolated workspace
in your original build shell. This command leaves an existing family intact.

```bash
test ! -e families/private_resnet18 && cp -R "$kit/families/private_resnet18" families/
```

Check that the agent wrote only the new family. The C++ classifier must
normalize the three channels exactly once and turn the interleaved pixels
into a channel-first tensor. Continue straight to step 3.

</TabItem>
<TabItem value="template" label="Use the tested family">

```bash
bash examples/private_model/run.sh install
```

Expect `Installed families/private_resnet18`. The command leaves an existing
family untouched. In a new checkout it installs these files.

- [support.py.in](@site/../examples/private_model/private_resnet18/support.py.in)
  becomes `support.py`, which selects the classification Task.
- [model.py](@site/../examples/private_model/private_resnet18/model.py) loads
  the state dict, exports the network to ONNX in memory and builds the
  TensorRT engine.
- [runtime/CMakeLists.txt](@site/../examples/private_model/private_resnet18/runtime/CMakeLists.txt)
  builds the shared library.
- [runtime/plugin.cpp](@site/../examples/private_model/private_resnet18/runtime/plugin.cpp)
  normalizes RGB, runs the engine and returns logits, the winning class
  and its softmax probability.

</TabItem>
</Tabs>

## 3. Build the deployment directory

```bash
bash examples/private_model/run.sh build
```

The [build script](@site/../examples/private_model/run.sh) compiles the CLI,
TensorRT backend and family library. It runs the Python builder and prints
the bundle header. Check these four fields before going on.

| Field | Expected value |
| --- | --- |
| Family | `private_resnet18` |
| Task | `classification` |
| Backend | `trt` |
| Engine section | `resnet18.plan` with nonzero length |

The script puts seven files under `build-private-resnet18/deploy/`.

<details>
<summary>What depends on what?</summary>

The CLI asks for a classification. Your family implements the Task and
asks the TensorRT backend to run the engine. All three depend on shared
[Model Connect interfaces](../../architecture/overview.md#what-depends-on-what).

```text
deploy/
├── resnet18.bundle                       Compiled model and weights
├── libtrtmc_model_private_resnet18.so     Family request handling
├── trtmc                                 Command-line application
├── libtrtmc_core.so                      Bundle and tensor operations
├── libtrtmc_runtime.so                   Loader
├── libtrtmc_c.so.1                       C API
└── libtrtmc_backend_trt.so               TensorRT execution
```

The loader reads the bundle to select two libraries. See
[how the libraries fit together](../../architecture/overview.md#how-the-shared-libraries-fit-together).
Keep the runtime, backend and family on the same interface revision.

</details>

## 4. Compare with PyTorch

```bash
bash examples/private_model/run.sh compare
```

**Expect five passes.** The [family test](@site/../examples/private_model/compare.py)
runs the staged classifier on exactly the PNGs used in step 1. It checks
the winning class, probability and all 1,000 logits per image. The example
requires the same class and uses `atol=1e-4`, `rtol=1e-5` for the numbers.

### Read the report

Open the printed `report.html` and search for `car`. **Native** is the
deployed command and **Reference** is PyTorch. The report previews a
subset of the logits. The test compares the complete outputs.

<Tabs>
<TabItem value="pass" label="Same image">

Both sides predicted class 817. Expand Details in your report to check
the recorded assertions.

![ResNet-18 comparison on the car image](@site/../examples/private_model/reports/results.jpg)

</TabItem>
<TabItem value="fail" label="Wrong image">

Run this command separately. It sends the lighthouse image to the deployed
classifier and keeps the car's PyTorch answer. The test should fail with
class 437 instead of 817 and print a new report path.

```bash
bash examples/private_model/run.sh mismatch
```

![ResNet-18 rejects the mismatched image and answer](@site/../examples/private_model/reports/mismatch.jpg)

The original inputs, model and successful report remain intact. This
intentional failure proves that the check can detect a wrong request.

</TabItem>
</Tabs>

<details>
<summary>Why did pytest pass without a comparison report?</summary>

The helper places the test inside `families/private_resnet18/tests/`,
uses a parameter named `case_name` and sets `TRTMC_E2E_ARTIFACT_DIR` to a
fresh directory. The test records each input, both answers and the
comparison. `python3 -m tools.e2e_report` renders those records. Running a
standalone test elsewhere can bypass evidence collection.

When an unexpected comparison fails, check the checkpoint version, RGB
order, resizing, normalization and tensor names before changing the model.
Keep the original accuracy criteria. Keep reports private because they
may include inputs and output data.

</details>

## 5. Deploy on your GPU

Copy only `build-private-resnet18/deploy/` to a compatible GPU machine.
Match the CPU architecture, GPU, driver, CUDA and TensorRT versions used to
build the engine. This example was tested on Linux aarch64 with a GB300,
CUDA 13.5, TensorRT 11.5.0.63, PyTorch 2.12.0 and torchvision 0.27.0.
Supply a 224 × 224 RGB PNG separately. To try the same command locally,
start at the checkout root.

```bash
cd build-private-resnet18/deploy
./trtmc classify resnet18.bundle --runtime-root . --image ../inputs/car.png
```

When capturing the result, parse standard output alone. Timing messages
go to standard error and can interrupt the JSON if both streams are merged.

Look for `"top_class":817`, `"top_score"` near 0.696 and 1,000 logits.
The CLI uses native C++. The build machine retains the PyTorch project
and original checkpoint.

<details>
<summary>Run from a new directory without the build tree</summary>

From the same shell inside `deploy/`, copy the deployment and the image
separately. The result should be identical.

```bash
trial=$(mktemp -d)
cp -R . "$trial/app"
cp ../inputs/car.png "$trial/"
(cd "$trial/app" && env -u PYTHONPATH ./trtmc classify resnet18.bundle --runtime-root . --image ../car.png)
```

On another machine, check the CPU architecture, GPU, driver, CUDA and
TensorRT compatibility. The local tests used Linux aarch64, GB300, CUDA
13.5 and TensorRT 11.5.0.63. They establish agreement on this configuration.

</details>

## Apply this to your own model

Start with your engineer's preprocessing, weights, input shapes and
expected outputs. Check for an existing family before writing a new one.
If the model needs an operation no existing Task can express, agree on
that interface before implementing the family.

<details>
<summary>How do I find the family ID and choose a command?</summary>

A checkpoint's `model_type` can differ from its family ID. When using
an existing family, first use the [Python builder](../../user-guides/build-a-bundle.md)
on the local checkpoint without `--family`. Inspect the bundle with the
native CLI. Use the reported `family` for `TRTMC_BUILD_FAMILIES` and the
`trtmc_model_<family>` target. The header's Task tells you which
[CLI operation](../../api/cli-reference.md) to use.

- **ResNet-18** uses `private_resnet18` and `classification`. Pass the PNG
  with `classify` and `--image`.
- **Qwen3-0.6B** uses `qwen` and `text_continuation`. Use `run` with `--prompt`
  or a JSON array in `--token-ids`.
- **all-MiniLM-L6-v2** uses `bert`. Build with `--task embedding`, then
  call `embed` with `--text` to obtain the normalized sentence vector.

For generation, match the tokenizer, chat template, precision and
generation limit. Use `--temperature 0 --top-k 1` for greedy decoding.
For Qwen3 chat with thinking disabled, use `--use-chat-template true
--enable-thinking false` and match those settings in the reference.
For a tokenizer check, replay the exact input IDs with `--token-ids`
as a JSON array. Check the first different token and both scores if the answers diverge.
For embeddings, check pooling, normalization, the output dimension and
truncation at the model's length limit. A cosine score alone can miss
errors in individual values.

</details>
