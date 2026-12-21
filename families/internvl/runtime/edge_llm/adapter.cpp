/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/internvl/runtime/edge_llm/adapter.h"

#include "families/internvl/runtime/edge_llm/request.h"
#include "families/internvl/runtime/task_inputs.h"
#include "trtmc/internal/model.h"

#include <NvInferRuntime.h>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime_api.h>
#include <dlfcn.h>
#ifdef TRTMC_INTERNVL_EDGE_012
#include <tensorrt_edgellm/common/trtInterop.h>
#include <tensorrt_edgellm/multimodal/common/imageUtils.h>
#include <tensorrt_edgellm/runtime/llmInferenceRuntime.h>
#include <tensorrt_edgellm/runtime/streaming.h>
#else
#include <edgellm/cpp/common/logger.h>
#include <edgellm/cpp/multimodal/common/imageUtils.h>
#include <edgellm/cpp/runtime/llmInferenceRuntime.h>
#include <edgellm/cpp/runtime/streaming.h>
#endif
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <set>
#include <stdexcept>
#include <sys/utsname.h>

namespace trtmc::internvl::edge_llm {
namespace {
using EdgeDataType = decltype(trt_edgellm::rt::Tensor{}.getDataType());
namespace fs = std::filesystem;

int positive_integer(const nlohmann::json& source, const char* key) {
    const auto& v = source.at(key);
    if (!v.is_number_integer() || (v.is_number_unsigned() && v.get<uint64_t>() > INT32_MAX) ||
        (!v.is_number_unsigned() && (v.get<int64_t>() <= 0 || v.get<int64_t>() > INT32_MAX)) ||
        v == 0)
        throw std::runtime_error(std::string("Invalid InternVL Edge integer: ") + key);
    return v.get<int>();
}

/// Turn CUDA failures into caller-visible load or inference errors.
void check_cuda(cudaError_t result) {
    if (result != cudaSuccess)
        throw std::runtime_error(std::string("InternVL Edge CUDA error: ") +
                                 cudaGetErrorString(result));
}

/// Reject an engine built for a different local GPU or CUDA/TensorRT runtime.
void validate_target(const nlohmann::json& target) {
    utsname host{};
    if (uname(&host) != 0)
        throw std::runtime_error("Cannot identify InternVL Edge runtime host");
    std::ifstream release("/etc/os-release");
    std::string line, os_version;
    while (std::getline(release, line)) {
        if (line.rfind("VERSION_ID=", 0) == 0) {
            os_version = line.substr(11);
            if (os_version.size() >= 2 && os_version.front() == char(34) &&
                os_version.back() == char(34))
                os_version = os_version.substr(1, os_version.size() - 2);
        }
    }
    int device = 0, cuda_version = 0;
    check_cuda(cudaGetDevice(&device));
    check_cuda(cudaRuntimeGetVersion(&cuda_version));
    cudaDeviceProp gpu{};
    check_cuda(cudaGetDeviceProperties(&gpu, device));
    const int trt_version = getInferLibVersion();
    const std::string trt =
        std::to_string(trt_version / 10000) + "." + std::to_string((trt_version % 10000) / 100) +
        "." + std::to_string(trt_version % 100) + "." + std::to_string(getInferLibBuildVersion());
    const std::string cuda =
        std::to_string(cuda_version / 1000) + "." + std::to_string((cuda_version % 1000) / 10);
    if (target.at("os") != "linux" || target.at("os_version") != os_version ||
        target.at("arch") != host.machine || target.at("sm") != gpu.major * 10 + gpu.minor ||
        target.at("cuda_version") != cuda || target.at("tensorrt_version") != trt)
        throw std::runtime_error(
            "InternVL Edge bundle requires its build GPU and CUDA/TensorRT stack");
}

/// Own extracted engine/checkpoint files until after the Edge runtime is destroyed.
class Artifacts {
  public:
    explicit Artifacts(const BundleReader& bundle, const nlohmann::json& marker) {
        std::set<std::string> names;
        for (const auto& entry : marker.at("artifacts")) {
            const auto name = entry.get<std::string>();
            if (!safe_artifact_path(name) || !names.insert(name).second ||
                !bundle.find_section(name))
                throw std::runtime_error("Invalid InternVL Edge artifact: " + name);
        }
        for (const auto* required :
             {"edge_llm/engine/visual/visual.engine", "edge_llm/engine/visual/config.json",
              "edge_llm/engine/llm.engine", "edge_llm/engine/config.json",
              "edge_llm/engine/tokenizer.json", "edge_llm/engine/tokenizer_config.json",
              "edge_llm/engine/chat_template.jinja", "edge_llm/checkpoint/config.json"})
            if (!names.count(required) || bundle.find_section(required)->length == 0)
                throw std::runtime_error(std::string("Required InternVL Edge artifact missing: ") +
                                         required);
        std::string pattern = (fs::temp_directory_path() / "trtmc-internvl-edge-XXXXXX").string();
        if (!mkdtemp(pattern.data()))
            throw std::runtime_error("Cannot create InternVL Edge artifact directory");
        root_ = pattern;
        try {
            for (const auto& name : names) {
                const auto destination = root_ / name;
                fs::create_directories(destination.parent_path());
                std::ofstream output(destination, std::ios::binary);
                bundle.copy_section(name, output);
                output.close();
                if (!output)
                    throw std::runtime_error("Cannot extract InternVL Edge artifact: " + name);
            }
        } catch (...) {
            cleanup();
            throw;
        }
    }
    ~Artifacts() { cleanup(); }
    Artifacts(const Artifacts&) = delete;
    Artifacts& operator=(const Artifacts&) = delete;
    std::string engine() const { return (root_ / "edge_llm/engine").string(); }
    std::string checkpoint() const { return (root_ / "edge_llm/checkpoint").string(); }

  private:
    void cleanup() noexcept {
        std::error_code ignored;
        fs::remove_all(root_, ignored);
    }
    fs::path root_;
};

/// Close the plugin handle after runtime destruction; registrations remain mapped.
struct CloseLibrary {
    void operator()(void* handle) const noexcept {
        if (handle)
            dlclose(handle);
    }
};

/// Initialize the CMake-installed adjacent plugin without process-global environment mutation.
std::unique_ptr<void, CloseLibrary> load_plugin() {
    Dl_info location{};
    if (!dladdr(reinterpret_cast<void*>(&create), &location) || !location.dli_fname)
        throw std::runtime_error("Cannot locate InternVL family library");
    const auto path =
        fs::absolute(location.dli_fname).parent_path() / "libNvInfer_edgellm_plugin.so";
    std::unique_ptr<void, CloseLibrary> plugin(
        dlopen(path.c_str(), RTLD_NOW | RTLD_GLOBAL | RTLD_NODELETE));
    if (!plugin)
        throw std::runtime_error("Cannot load CMake-installed Edge plugin: " +
                                 std::string(dlerror()));
    using Initialize = bool (*)(void*, const char*);
    auto initialize = reinterpret_cast<Initialize>(dlsym(plugin.get(), "initEdgellmPlugins"));
#ifdef TRTMC_INTERNVL_EDGE_012
    auto* logger = static_cast<nvinfer1::ILogger*>(&trt_edgellm::TrtLogger::instance());
#else
    auto* logger = static_cast<nvinfer1::ILogger*>(&trt_edgellm::gLogger);
#endif
    if (!initialize || !initialize(logger, ""))
        throw std::runtime_error("Cannot initialize InternVL Edge plugin");
    return plugin;
}

/// Stream ownership is independent of construction success and outlives the Edge instance.
class Stream {
  public:
    Stream() { check_cuda(cudaStreamCreateWithFlags(&value_, cudaStreamNonBlocking)); }
    ~Stream() { cudaStreamDestroy(value_); }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
    cudaStream_t get() const { return value_; }

  private:
    cudaStream_t value_{nullptr};
};

/// Validate the admitted raw-tokenizer policy from immutable bundle bytes.
void validate_bundle_tokenizer(const BundleReader& bundle) {
    const auto bytes = bundle.read_section("edge_llm/engine/tokenizer.json");
    const auto config = bundle.read_section("edge_llm/engine/tokenizer_config.json");
    validate_raw_tokenizer(nlohmann::json::parse(bytes.begin(), bytes.end()),
                           nlohmann::json::parse(config.begin(), config.end()));
}

/// Thin persistent Edge API adapter; serialization prevents concurrent use of Edge request state.
class EdgeTask final : public ITextGeneration,
                       public IVisionLanguageGeneration,
                       public internal::IModel,
                       public internal::ITextContinuation,
                       public internal::IImagesTextToText {
  public:
    EdgeTask(const BundleReader& bundle, const nlohmann::json& marker, int capacity, int limit,
             int vocabulary)
        : artifacts_(bundle, marker), plugin_(load_plugin()),
          runtime_(artifacts_.engine(), artifacts_.engine(),
                   std::unordered_map<std::string, std::string>{}, stream_.get(),
                   trt_edgellm::rt::ContextCacheConfig{}, artifacts_.checkpoint()),
          capacity_(capacity), input_limit_(limit), vocabulary_(vocabulary),
          primary_(bundle.info().task) {
        validate_bundle_tokenizer(bundle);
        const auto bytes = bundle.read_section("edge_llm/engine/visual/config.json");
        const auto visual = nlohmann::json::parse(bytes.begin(), bytes.end()).at("builder_config");
        min_visual_ = positive_integer(visual, "min_image_tokens");
        max_visual_ = positive_integer(visual, "max_image_tokens_per_image");
        if (min_visual_ % 256 || max_visual_ % 256 || max_visual_ < min_visual_ ||
            max_visual_ > 13 * 256)
            throw std::runtime_error("Invalid InternVL Edge visual profile");
        if (min_visual_ < capacity_ && min_visual_ < input_limit_) {
            // Count the template with its image placeholder before attaching pixels.
            const auto frame = make_request("", TextGenerationConfig{}, true);
            const auto counts = runtime_.countPromptTokens(frame);
            if (counts.size() != 1 || counts.front() <= 0)
                throw std::runtime_error("InternVL Edge returned an invalid template length");
            image_fits_ = image_profile_fits(counts.front(), min_visual_, input_limit_, capacity_);
        }
        if (!image_fits_ && primary_ == internal::IImagesTextToText::kTask)
            throw std::invalid_argument("InternVL Edge image prefix does not fit the profile");
    }

    const char* task() const noexcept override { return primary_.c_str(); }
    std::vector<internal::TaskInstance> task_bindings() override {
        std::vector<internal::TaskInstance> out;
        if (image_fits_)
            out.push_back(internal::bind<internal::IImagesTextToText>(*this, task_fields_.entries));
        out.push_back(internal::bind<internal::ITextContinuation>(*this, task_fields_.entries));
        return out;
    }
    TextResult run(const internal::TextContinuationRequest& input,
                   internal::ConfigView options) override {
        const auto cfg = task_config(options, task_fields_, vocabulary_, true);
        if (const auto* text = std::get_if<std::string_view>(&input.prefix)) {
            validate_borrowed_text(*text, false);
            if (text->empty())
                return {};
            return generate(std::string(*text), cfg);
        }
        const auto ids = std::get<Span<const int32_t>>(input.prefix);
        if (ids.empty())
            return {};
        auto request = make_token_request(ids, cfg, input_limit_, capacity_, vocabulary_);
        return complete(request);
    }
    TextResult run(const internal::ImagesTextToTextRequest& input,
                   internal::ConfigView options) override {
        const auto cfg = task_config(options, task_fields_, vocabulary_, true);
        const auto operands = image_prompt(input);
        validate_borrowed_text(operands.prompt, true);
        auto request = make_request(std::string(operands.prompt), cfg, true);
        std::vector<uint8_t> owned;
        const auto bytes = rgb_bytes(operands.image, owned);
        return complete(request, bytes, static_cast<int32_t>(operands.image.height),
                        static_cast<int32_t>(operands.image.width));
    }
    std::int32_t default_max_new_tokens() const override {
        return std::max(1, capacity_ - input_limit_ - kDecodeHeadroom);
    }

    /// Drain work from failed requests before destroying the runtime and its weight buffers.
    ~EdgeTask() override { cudaStreamSynchronize(stream_.get()); }

    /// No-image calls retain native raw semantics, including ignored chat/thinking flags.
    TextResult generate(const std::string& prompt, const TextGenerationConfig& config) override {
        return generate(prompt, nullptr, 0, 0, config);
    }

    /// Invoke the full Edge visual and LLM runtime once; never retry inference natively.
    TextResult generate(const std::string& prompt, const float* pixels, std::int32_t height,
                        std::int32_t width, const TextGenerationConfig& config) override {
        auto bytes = image_bytes(pixels, height, width);
        auto request = make_request(prompt, config, !bytes.empty());
        return complete(request, {bytes.data(), bytes.size()}, height, width);
    }

  private:
    static void attach_image(trt_edgellm::rt::LLMGenerationRequest& request,
                             Span<const uint8_t> pixels, int32_t height, int32_t width) {
        trt_edgellm::rt::Tensor tensor({1, height, width, 3}, trt_edgellm::rt::DeviceType::kCPU,
                                       EdgeDataType::kUINT8);
        std::memcpy(tensor.rawPointer(), pixels.data(), pixels.size());
        request.requests.front().imageBuffers.emplace_back(std::move(tensor));
    }
    TextResult complete(trt_edgellm::rt::LLMGenerationRequest& request,
                        Span<const uint8_t> pixels = {}, int32_t height = 0, int32_t width = 0) {
        const auto requested_budget = request.maxGenerateLength;
        std::lock_guard<std::mutex> lock(mutex_);
        try {
            if (request.preTokenizedInputIds.empty()) {
                // Count the formatted request before attaching pixels, then use Edge's own grid.
                const auto counts = runtime_.countPromptTokens(request);
                if (counts.size() != 1 || counts.front() <= 0)
                    throw std::runtime_error("InternVL Edge returned an invalid prompt length");
                int64_t length = counts.front();
                if (!pixels.empty()) {
                    const auto [h, w] = trt_edgellm::rt::imageUtils::computeBestBlockGridForResize(
                        height, width, min_visual_, max_visual_, 448, 448, 256);
                    if (h <= 0 || w <= 0 || h % 448 || w % 448 || h > 12 * 448 || w > 12 * 448)
                        throw std::runtime_error("Invalid InternVL Edge image grid");
                    const auto blocks = (h / 448) * (w / 448);
                    const auto views = blocks + (blocks > 1 || min_visual_ > 256 ? 1 : 0);
                    length += views * 256 + 1;
                }
                validate_capacity(length, input_limit_, capacity_, requested_budget);
                if (!pixels.empty())
                    attach_image(request, pixels, height, width);
            }
            trt_edgellm::rt::LLMGenerationResponse response{};
            if (!runtime_.handleRequest(request, response, stream_.get()))
                throw std::runtime_error("InternVL Edge generation failed");
            // Actual media expansion plus ORIGINAL budget, even for early EOS.
            validate_response(response, input_limit_, capacity_, requested_budget);
            if (std::any_of(response.outputIds.front().begin(), response.outputIds.front().end(),
                            [&](auto id) { return id < 0 || id >= vocabulary_; }))
                throw std::runtime_error("InternVL Edge returned an out-of-vocabulary token");
            check_cuda(cudaStreamSynchronize(stream_.get()));
            return {std::move(response.outputTexts.front()), std::move(response.outputIds.front())};
        } catch (const std::runtime_error& error) {
            check_cuda(cudaStreamSynchronize(stream_.get()));
            if (input_too_long(error.what()))
                throw internal::ConfigError("InternVL Edge prompt exceeds the loaded context");
            throw;
        } catch (...) {
            // Image buffers must outlive outstanding DMA, including a failed request.
            cudaStreamSynchronize(stream_.get());
            throw;
        }
    }

  private:
    // Reverse destruction order keeps weights, plugin and stream alive throughout Edge teardown.
    Artifacts artifacts_;
    std::unique_ptr<void, CloseLibrary> plugin_;
    Stream stream_;
    trt_edgellm::rt::LLMInferenceRuntime runtime_;
    int capacity_;
    int input_limit_;
    int vocabulary_;
    const TaskFields task_fields_{default_max_new_tokens()};
    std::string primary_;
    int min_visual_{}, max_visual_{};
    bool image_fits_{false};
    std::mutex mutex_;
};
} // namespace

ITask* create(const BundleReader& bundle) {
    const auto bytes = bundle.read_section("edge_llm.json");
    const auto marker = nlohmann::json::parse(bytes.begin(), bytes.end());
    const auto& revision = marker.at("edge_revision");
#ifdef TRTMC_INTERNVL_EDGE_012
    const bool compatible =
        marker.at("edge_release") == kRelease && (revision.is_null() || revision == kRevision);
    const bool packed_flow = marker.value("builder_flow", "") == "direct";
#else
    const bool compatible = revision == kRevision;
    const bool packed_flow = marker.value("builder_flow", "") == "onnx";
#endif
#ifdef TRTMC_INTERNVL_EDGE_PATCH_1
    const bool language_fp8 =
        marker.at("weight_format") == "fp8" && marker.value("builder_flow", "") == "onnx";
#else
    const bool language_fp8 = false;
#endif
    const auto capacity = positive_integer(marker, "max_sequence_length"),
               input_limit = positive_integer(marker, "max_input_length");
    if (marker.at("version") != 1 || !compatible || capacity <= 1 + kDecodeHeadroom ||
        input_limit > capacity || marker.at("max_batch_size") != 1 ||
        marker.at("precision") != "fp16" ||
        (marker.at("weight_format") != "fp16" && !language_fp8 &&
         !(marker.at("weight_format") == "int4_awq" && packed_flow)) ||
        marker.at("component_weight_formats").at("llm") != marker.at("weight_format") ||
        marker.at("component_weight_formats").at("visual") != "fp16" ||
        marker.at("visual_image_tokens") != 256 || !marker.at("artifacts").is_array())
        throw std::runtime_error("Invalid InternVL Edge bundle contract");
    const auto checkpoint_bytes = bundle.read_section("edge_llm/checkpoint/config.json");
    const auto checkpoint = nlohmann::json::parse(checkpoint_bytes.begin(), checkpoint_bytes.end());
    const auto& text = checkpoint.contains("text_config")  ? checkpoint.at("text_config")
                       : checkpoint.contains("llm_config") ? checkpoint.at("llm_config")
                                                           : checkpoint;
    const int vocabulary = positive_integer(text, "vocab_size");
    validate_target(marker.at("target"));
    return new EdgeTask(bundle, marker, capacity, input_limit, vocabulary);
}

} // namespace trtmc::internvl::edge_llm
