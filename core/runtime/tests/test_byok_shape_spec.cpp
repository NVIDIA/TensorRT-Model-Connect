/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../byok/tvm_ffi_kernel_plugin.h"

#include <NvInfer.h>
#include <array>
#include <cstdint>
#include <iostream>
#include <memory>
#include <string>

extern "C" void tvm_ffi_plugin_force_link();

namespace {

int failures = 0;

void check(bool condition, const char* name) {
    if (!condition) {
        std::cerr << "FAIL: " << name << '\n';
        ++failures;
    }
}

class TestLogger : public nvinfer1::ILogger {
  public:
    void log(Severity severity, const char* message) noexcept override {
        if (severity <= Severity::kERROR)
            std::cerr << "[TRT] " << message << '\n';
    }
};

// TensorRT supplies the real expression builder during network shape analysis.
// Its public SDK does not support constructing one in the CPU parser test.
// This probe neither builds an engine nor enqueues the placeholder kernel.
bool saw_symbolic_dimensions = false;

void verify_output_expressions(const nvinfer1::DimsExprs& output,
                               const nvinfer1::DimsExprs* inputs) {
    if (output.nbDims != 3)
        return;
    check(output.d[0] == inputs[0].d[0], "first output preserves input0 axis0 expression");
    check(output.d[1] != nullptr && output.d[1]->isConstant() &&
              output.d[1]->getConstantValue() == 64,
          "middle output dimension is constant 64");
    check(output.d[2] == inputs[1].d[2], "last output preserves input1 axis2 expression");
    if (output.d[0] != nullptr && output.d[2] != nullptr)
        saw_symbolic_dimensions =
            saw_symbolic_dimensions || (!output.d[0]->isConstant() && !output.d[2]->isConstant());
}

void verify_negative_shape_requests(trtmc::TvmFfiKernelPluginV3& plugin,
                                    const nvinfer1::DimsExprs* inputs, int32_t count,
                                    nvinfer1::IExprBuilder& builder) {
    nvinfer1::DimsExprs scratch[1]{};
    nvinfer1::DimsExprs invalid_inputs[] = {inputs[0], inputs[1]};
    invalid_inputs[1].nbDims = 2;
    check(plugin.trtmc::TvmFfiKernelPluginV3::getOutputShapes(invalid_inputs, count, nullptr, 0,
                                                              scratch, 1, builder) != 0,
          "axis outside the selected input rank is rejected");
    check(plugin.trtmc::TvmFfiKernelPluginV3::getOutputShapes(inputs, count, inputs, 1, scratch, 1,
                                                              builder) != 0,
          "nonzero shape-tensor inputs are rejected");
}

class ShapeResolutionProbe final : public trtmc::TvmFfiKernelPluginV3 {
  public:
    ShapeResolutionProbe()
        : TvmFfiKernelPluginV3(
              "example.identity_copy",
              R"({"num_inputs":2,"num_outputs":1,"outputs":[{"dims":[{"input":0,"axis":0},64,{"input":1,"axis":2}],"dtype":"float32"}],"workspace_bytes":0})") {
    }

    ShapeResolutionProbe* clone() noexcept override { return new ShapeResolutionProbe(); }

    int32_t getOutputShapes(const nvinfer1::DimsExprs* inputs, int32_t count,
                            const nvinfer1::DimsExprs* shape_inputs, int32_t shape_count,
                            nvinfer1::DimsExprs* outputs, int32_t output_count,
                            nvinfer1::IExprBuilder& builder) noexcept override {
        const int32_t status = TvmFfiKernelPluginV3::getOutputShapes(
            inputs, count, shape_inputs, shape_count, outputs, output_count, builder);
        check(status == 0, "valid symbolic shape resolution succeeds");
        check(count == 2 && output_count == 1 && inputs[0].nbDims == 2 && inputs[1].nbDims == 3,
              "shape probe receives both input ranks");
        if (status != 0 || count != 2 || output_count != 1)
            return status;
        check(outputs[0].nbDims == 3, "mixed shape resolves to rank three");
        verify_output_expressions(outputs[0], inputs);
        verify_negative_shape_requests(*this, inputs, count, builder);
        return status;
    }
};

void test_symbolic_output_dimensions() {
    TestLogger logger;
    auto* builder = nvinfer1::createInferBuilder(logger);
    check(builder != nullptr, "GPU dimension test requires a TensorRT builder");
    if (builder == nullptr)
        return;
    auto* network = builder->createNetworkV2(0);
    nvinfer1::ITensor* inputs[] = {
        network->addInput("left", nvinfer1::DataType::kFLOAT, nvinfer1::Dims{2, {-1, 3}}),
        network->addInput("right", nvinfer1::DataType::kFLOAT, nvinfer1::Dims{3, {5, 7, -1}})};
    ShapeResolutionProbe plugin;
    auto* layer = network->addPluginV3(inputs, 2, nullptr, 0, plugin);
    check(layer != nullptr, "mixed-dimension V3 plugin layer created");
    if (layer != nullptr) {
        const auto shape = layer->getOutput(0)->getDimensions();
        check(shape.nbDims == 3 && shape.d[0] == -1 && shape.d[1] == 64 && shape.d[2] == -1,
              "mixed output retains both independent dynamic dimensions");
    }
    check(saw_symbolic_dimensions, "dimension checks use real nonconstant TensorRT expressions");
    delete network;
    delete builder;
}

nvinfer1::IPluginCreatorV3One* find_v3_creator() {
    return dynamic_cast<nvinfer1::IPluginCreatorV3One*>(
        getPluginRegistry()->getCreator("TvmFfiKernel", "2", ""));
}

nvinfer1::IPluginV3OneBuild* build_capability(nvinfer1::IPluginV3* plugin) {
    return static_cast<nvinfer1::IPluginV3OneBuild*>(
        plugin->getCapabilityInterface(nvinfer1::PluginCapabilityType::kBUILD));
}

nvinfer1::IPluginV3OneRuntime* runtime_capability(nvinfer1::IPluginV3* plugin) {
    return static_cast<nvinfer1::IPluginV3OneRuntime*>(
        plugin->getCapabilityInterface(nvinfer1::PluginCapabilityType::kRUNTIME));
}

std::unique_ptr<nvinfer1::IPluginV3>
create_with_phase(const std::string& spec,
                  nvinfer1::TensorRTPhase phase = nvinfer1::TensorRTPhase::kBUILD,
                  bool terminated = false) {
    auto* creator = find_v3_creator();
    if (creator == nullptr)
        return nullptr;
    const std::string kernel = "test.kernel";
    nvinfer1::PluginField fields[] = {
        {"kernel_name", kernel.data(), nvinfer1::PluginFieldType::kCHAR,
         static_cast<int32_t>(kernel.size() + terminated)},
        {"shape_spec", spec.data(), nvinfer1::PluginFieldType::kCHAR,
         static_cast<int32_t>(spec.size() + terminated)},
    };
    nvinfer1::PluginFieldCollection collection{2, fields};
    return std::unique_ptr<nvinfer1::IPluginV3>(
        creator->createPlugin("shape_spec_test", &collection, phase));
}

void require_rejected(const std::string& spec, const char* name) {
    auto plugin = create_with_phase(spec);
    check(plugin == nullptr, name);
}

nvinfer1::DynamicPluginTensorDesc make_desc(nvinfer1::DataType dtype,
                                            nvinfer1::TensorFormat format) {
    nvinfer1::DynamicPluginTensorDesc desc{};
    desc.desc.type = dtype;
    desc.desc.format = format;
    return desc;
}

void test_same_as_input_shape_spec() {
    const std::string valid =
        R"({"num_inputs":1,"num_outputs":1,"outputs":[{"dims":"same_as_input_0","dtype":"float32"}],"workspace_bytes":0})";
    auto plugin = create_with_phase(valid);
    check(plugin != nullptr, "valid same_as_input_0 shape spec accepted");
    if (!plugin)
        return;
    auto* build = build_capability(plugin.get());
    check(build != nullptr, "same_as_input_0 exposes kBUILD capability");
    if (!build)
        return;
    const nvinfer1::DataType half_input[] = {nvinfer1::DataType::kHALF};
    nvinfer1::DataType outputs[1]{};
    check(build->getOutputDataTypes(outputs, 1, half_input, 1) == 0 &&
              outputs[0] == nvinfer1::DataType::kFLOAT,
          "explicit float32 output does not inherit the input dtype");
    check(build->getWorkspaceSize(nullptr, 1, nullptr, 1) == 0U,
          "zero workspace spec requests zero bytes");
}

void test_heterogeneous_outputs_and_workspace() {
    const std::string spec =
        R"({"num_inputs":1,"num_outputs":3,"outputs":[{"dims":[4],"dtype":"float32"},{"dims":[4],"dtype":"bfloat16"},{"dims":[4],"dtype":"int32"}],"workspace_bytes":33554432})";
    auto plugin = create_with_phase(spec);
    check(plugin != nullptr, "heterogeneous multi-output spec accepted");
    if (!plugin)
        return;
    auto* build = build_capability(plugin.get());
    check(build != nullptr, "kBUILD capability available");
    if (!build)
        return;
    const nvinfer1::DataType half_input[] = {nvinfer1::DataType::kHALF};
    nvinfer1::DataType outputs[3]{};
    check(build->getOutputDataTypes(outputs, 3, half_input, 1) == 0,
          "getOutputDataTypes succeeds for heterogeneous outputs");
    check(outputs[0] == nvinfer1::DataType::kFLOAT && outputs[1] == nvinfer1::DataType::kBF16 &&
              outputs[2] == nvinfer1::DataType::kINT32,
          "explicit output dtypes map to exact TensorRT DataType values including kBF16");
    check(build->getWorkspaceSize(nullptr, 1, nullptr, 3) == 33554432U + 255U,
          "getWorkspaceSize pads non-zero workspace for 256-byte alignment");

    std::array<nvinfer1::DynamicPluginTensorDesc, 4> valid_io = {
        make_desc(nvinfer1::DataType::kHALF, nvinfer1::TensorFormat::kLINEAR),
        make_desc(nvinfer1::DataType::kFLOAT, nvinfer1::TensorFormat::kLINEAR),
        make_desc(nvinfer1::DataType::kBF16, nvinfer1::TensorFormat::kLINEAR),
        make_desc(nvinfer1::DataType::kINT32, nvinfer1::TensorFormat::kLINEAR),
    };
    check(build->supportsFormatCombination(0, valid_io.data(), 1, 3), "kHALF input accepted");
    check(build->supportsFormatCombination(2, valid_io.data(), 1, 3),
          "declared kBF16 output accepted");
    valid_io[0].desc.format = nvinfer1::TensorFormat::kCHW2;
    check(!build->supportsFormatCombination(0, valid_io.data(), 1, 3),
          "non-linear tensor format rejected");
}

void check_serialized_char_field(const nvinfer1::PluginField& field, const char* expected_name,
                                 const std::string& expected_value) {
    check(field.name != nullptr && std::string(field.name) == expected_name,
          "serialized field name matches");
    check(field.type == nvinfer1::PluginFieldType::kCHAR, "serialized field type is kCHAR");
    check(field.data != nullptr && field.length == static_cast<int32_t>(expected_value.size()) &&
              std::string(static_cast<const char*>(field.data),
                          static_cast<std::size_t>(field.length)) == expected_value,
          "serialized field content matches");
}

const nvinfer1::PluginFieldCollection* two_serialized_fields(nvinfer1::IPluginV3* plugin) {
    auto* runtime = runtime_capability(plugin);
    const auto* fields = runtime ? runtime->getFieldsToSerialize() : nullptr;
    if (fields == nullptr || fields->nbFields != 2 || fields->fields == nullptr)
        return nullptr;
    return fields;
}

void test_onnx_char_terminators() {
    const std::string spec =
        R"({"num_inputs":1,"num_outputs":1,"outputs":[{"dims":"same_as_input_0","dtype":"float32"}],"workspace_bytes":0})";
    auto plugin = create_with_phase(spec, nvinfer1::TensorRTPhase::kBUILD, true);
    check(plugin != nullptr, "ONNX CHAR terminators accepted");
    const auto* fields = plugin ? two_serialized_fields(plugin.get()) : nullptr;
    check(fields != nullptr, "ONNX plugin exposes serialized CHAR fields");
    if (fields) {
        check_serialized_char_field(fields->fields[0], "kernel_name", "test.kernel");
        check_serialized_char_field(fields->fields[1], "shape_spec", spec);
    }
}

void verify_deserialized_plugin(nvinfer1::IPluginV3* deserialized,
                                const std::string& expected_spec) {
    auto* build = build_capability(deserialized);
    check(build != nullptr, "deserialized plugin exposes kBUILD capability");
    if (build) {
        const nvinfer1::DataType in_types[] = {nvinfer1::DataType::kFLOAT,
                                               nvinfer1::DataType::kFLOAT};
        nvinfer1::DataType out_types[1]{};
        check(build->getOutputDataTypes(out_types, 1, in_types, 2) == 0,
              "deserialized plugin resolves output dtypes");
        check(out_types[0] == nvinfer1::DataType::kBF16,
              "deserialized plugin preserves bfloat16 output dtype");
    }
    const auto* fields = two_serialized_fields(deserialized);
    check(fields != nullptr, "deserialized plugin preserves serialized fields");
    if (fields) {
        check_serialized_char_field(fields->fields[0], "kernel_name", "test.kernel");
        check_serialized_char_field(fields->fields[1], "shape_spec", expected_spec);
    }
}

void test_serialization_and_clone_lifetime() {
    auto* creator = find_v3_creator();
    const std::string mixed =
        R"({"num_inputs":2,"num_outputs":1,"outputs":[{"dims":[{"input":0,"axis":0},64,{"input":1,"axis":2}],"dtype":"bfloat16"}],"workspace_bytes":0})";
    auto original = create_with_phase(mixed, nvinfer1::TensorRTPhase::kBUILD);
    check(original != nullptr && creator != nullptr,
          "mixed fixed and input-axis dimensions accepted");
    if (!original || !creator)
        return;

    std::unique_ptr<nvinfer1::IPluginV3> cloned(original->clone());
    check(cloned != nullptr, "input-axis shape specification survives cloning");
    original.reset();
    if (!cloned)
        return;

    const auto* fields = two_serialized_fields(cloned.get());
    check(fields != nullptr,
          "cloned plugin serialized fields remain valid after source destruction");
    if (!fields)
        return;
    check_serialized_char_field(fields->fields[0], "kernel_name", "test.kernel");
    check_serialized_char_field(fields->fields[1], "shape_spec", mixed);

    std::unique_ptr<nvinfer1::IPluginV3> deserialized(
        creator->createPlugin("deserialized", fields, nvinfer1::TensorRTPhase::kRUNTIME));
    check(deserialized != nullptr, "kRUNTIME deserialization from getFieldsToSerialize succeeds");
    if (deserialized)
        verify_deserialized_plugin(deserialized.get(), mixed);

    nvinfer1::PluginField missing_kernel[] = {fields->fields[1]};
    nvinfer1::PluginFieldCollection missing_kernel_fc{1, missing_kernel};
    std::unique_ptr<nvinfer1::IPluginV3> rejected(creator->createPlugin(
        "missing_kernel", &missing_kernel_fc, nvinfer1::TensorRTPhase::kRUNTIME));
    check(rejected == nullptr, "kRUNTIME deserialization rejects missing kernel_name field");
}

void test_invalid_shape_specs() {
    require_rejected("{", "invalid JSON rejected");
    require_rejected(
        R"({"num_inputs":1,"num_outputs":1,"outputs":[{"dims":[1],"dtype":"unknown"}],"workspace_bytes":0})",
        "unknown dtype rejected");
    require_rejected(
        R"({"num_inputs":1,"num_outputs":1,"outputs":[{"dims":[1,1,1,1,1,1,1,1,1],"dtype":"float32"}],"workspace_bytes":0})",
        "rank above eight rejected");
    require_rejected(
        R"({"num_inputs":1,"num_outputs":2,"outputs":[{"dims":[1],"dtype":"float32"}],"workspace_bytes":0})",
        "output count mismatch rejected");
    require_rejected(
        R"({"num_inputs":1,"num_outputs":1,"outputs":[{"dims":[1],"dtype":"float32"}],"workspace_bytes":0,"unknown":1})",
        "unknown root field rejected");

    for (const auto* dimension :
         {R"({"input":1,"axis":0})", R"({"input":-1,"axis":0})", R"({"input":0,"axis":-1})",
          R"({"input":0,"axis":8})", R"({"input":0,"axis":0,"extra":0})", R"({"input":0})",
          R"({"input":0.0,"axis":0})", "2147483648", "0", "-1"}) {
        require_rejected(std::string(R"({"num_inputs":1,"num_outputs":1,"outputs":[{"dims":[)") +
                             dimension + R"(],"dtype":"float32"}],"workspace_bytes":0})",
                         "invalid fixed dimension or input-axis reference rejected");
    }
}

} // namespace

int main(int argc, char** argv) {
    tvm_ffi_plugin_force_link();
    if (argc > 1) {
        if (argc != 2 || std::string(argv[1]) != "--gpu-dimensions")
            return 2;
        test_symbolic_output_dimensions();
    }
    test_same_as_input_shape_spec();
    test_heterogeneous_outputs_and_workspace();
    test_serialization_and_clone_lifetime();
    test_onnx_char_terminators();
    test_invalid_shape_specs();
    return failures == 0 ? 0 : 1;
}
