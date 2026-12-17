# Deploy a private PyTorch model with ResNet-18

Your engineer has a working classifier. You need a directory you can copy
to a GPU machine and a way to check the answers before shipping it.

This tutorial uses the **pretrained timm ResNet-18** as the handoff. You
will keep its weights local, add one family, compare five images against
PyTorch and run the native CLI. Everything here runs without the website.

## 1. Get the model and known answers

Use a **fresh private checkout**, Bash at its root, and one visible NVIDIA
GPU. The Linux build environment needs CMake, Ninja, a C++17 compiler,
nlohmann-json, CUDA, TensorRT 11 with its Python bindings and ONNX parser,
PyTorch, matching torchvision, ONNX, Pillow, NumPy, Safetensors and pytest.
The [root Dockerfile](../../Dockerfile) provides the tested dependencies.
Use paths visible **inside** the build environment. The prepare command
checks the Python dependencies and sets a fallback `USER` in containers
with an unmapped numeric user ID.

If the model is already on disk, set `RESNET18_DIR` to the directory
containing `config.json` and `model.safetensors`. For example, if you
mounted that directory at `/model`, run `export RESNET18_DIR=/model`.

<details>
<summary>Need the public example weights?</summary>

Get the two files from the [pinned checkpoint](https://huggingface.co/timm/resnet18.a1_in1k/tree/491b427b45c94c7fb0e78b5474cc919aff584bbf).
With the Hugging Face CLI you can populate the cache on a connected machine.

```bash
hf download timm/resnet18.a1_in1k config.json model.safetensors \
  --revision 491b427b45c94c7fb0e78b5474cc919aff584bbf
```

Use the printed snapshot directory as `RESNET18_DIR`. If transferring it
to another machine, copy the contents of the two files, following any
cache symlinks. The rest of the tutorial runs offline.

</details>

Run the engineer's [reference script](reference.py) via the helper.

```bash
bash examples/private_model/run.sh prepare "$RESNET18_DIR"
```

The script checks the weight digest, loads the trained tensors strictly,
and writes a local copy under `build-private-resnet18/checkpoint/`. The
original timm config has no `model_type`. The copy adds `private_resnet18`
so Model Connect can route it to your family. Five source images from
the checkout become 224 × 224 RGB PNGs in `build-private-resnet18/inputs/`.
Each PNG has a JSON file containing PyTorch's 1,000 logits, winning class
and probability. Expect `car 817 sports car`. These are model predictions.

## 2. Create the family

Choose **one** path. Use the supplied [family template](private_resnet18/)
to reproduce the example, or ask an agent to implement the same contract.

### Install the supplied implementation

```bash
bash examples/private_model/run.sh install
```

Expect `Installed families/private_resnet18`. The command refuses to
overwrite an existing implementation. The helper renders the
[support declaration](private_resnet18/support.py.in) into `support.py`.

### Or generate the implementation with an agent

Skip `install`. Give the agent a **separate workspace**. The build checkout now contains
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

Review the generated builder and C++ implementation. The engine starts
after normalization. The application supplies the resized and cropped
image. Normalizing twice will change the answer.

## 3. Build the deployment directory

```bash
bash examples/private_model/run.sh build
```

[run.sh](run.sh) configures CMake for just this family and builds the CLI,
backend and shared library. The Python builder converts the checkpoint
and the CLI inspects the bundle. Check for `private_resnet18`,
`classification`, `trt` and `resnet18.plan`. The script collects seven
files in `build-private-resnet18/deploy/`.

## 4. Check the deployment against PyTorch

```bash
bash examples/private_model/run.sh compare
```

Require **5 passed** and open the printed HTML report. The plot previews
only a subset of the scores. The helper places
[the test](compare.py) in `families/private_resnet18/tests/` so pytest
records evidence. Each case checks top-1, the winning probability and all
1,000 logits with `atol=1e-4` and `rtol=1e-5`. The report calls the PyTorch
side **Reference** and the deployed side **Native**. Each run has its own
results directory. Keep results private.

![ResNet-18 logits from PyTorch and TensorRT](reports/results.jpg)

<details>
<summary>Prove the comparison can catch a wrong input</summary>

Run the following command separately. It deliberately sends the lighthouse
image while keeping the car's expected answer. Expect a nonzero exit,
one failed test and a separate report. The original images, weights and
successful report remain unchanged.

```bash
bash examples/private_model/run.sh mismatch
```

![The classifier got a different image from the reference](reports/mismatch.jpg)

</details>

## 5. Deploy and classify an image

Copy only `build-private-resnet18/deploy/` to a compatible GPU machine.
Match the CPU architecture, GPU, driver, CUDA and TensorRT versions used to
build the engine. This example was tested on Linux aarch64 with a GB300,
CUDA 13.5, TensorRT 11.5.0.63, PyTorch 2.12.0 and torchvision 0.27.0.
Supply an RGB PNG of exactly 224 × 224 pixels separately. To test locally
from the checkout root, run the following.

```bash
cd build-private-resnet18/deploy
./trtmc classify resnet18.bundle --runtime-root . --image ../inputs/car.png
```

When capturing the result, parse standard output alone. Timing messages
go to standard error and can interrupt the JSON if both streams are merged.

To check that nothing in the build tree is required, try the same request
from a new directory in the same shell inside `deploy/`.

```bash
trial=$(mktemp -d)
cp -R . "$trial/app"
cp ../inputs/car.png "$trial/"
(cd "$trial/app" && env -u PYTHONPATH ./trtmc classify resnet18.bundle --runtime-root . --image ../car.png)
```

Look for `"top_class":817`, `"top_score"` near 0.696 and 1,000 logits.
For a separate target, replace the image path with its local filename.
Keep the bundle and executable code protected. The target needs compatible
CUDA and TensorRT libraries. It can run without the Python project or raw
checkpoint.

## Adapting the example

Keep the real inference code, checkpoint format, input processing and
acceptance criteria together. Change the model-specific code in
[model.py](private_resnet18/model.py) and [plugin.cpp](private_resnet18/runtime/plugin.cpp).
Keep `model_type`, family name, Task and engine tensor names consistent.
If an existing family supports your model, reuse it. Have the builder
select it from your checkpoint, then read the family and Task in
`trtmc inspect`. The model type alone can be misleading. For example,
Qwen3 text generation uses family `qwen`, Task `text_continuation` and
command `run`. For all-MiniLM-L6-v2, family `bert` needs an explicit
`--task embedding` to produce normalized sentence vectors with `embed`.

The [interactive tutorial](https://nvidia.github.io/TensorRT-Model-Connect/tutorials/advanced/private-model)
covers family discovery and other Tasks.
