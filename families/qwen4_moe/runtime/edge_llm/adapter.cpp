/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/qwen4_moe/runtime/edge_llm/adapter.h"

#include "families/qwen4_moe/runtime/edge_llm/media.h"
#include "families/qwen4_moe/runtime/edge_llm/ple_cache.h"

#include <NvInferRuntime.h>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime_api.h>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <set>
#include <stdexcept>
#include <sys/utsname.h>
#include <tensorrt_edgellm/common/trtInterop.h>
#include <tensorrt_edgellm/runtime/llmInferenceRuntime.h>
#include <tensorrt_edgellm/runtime/streaming.h>

namespace trtmc::qwen4_moe::edge_llm {
namespace {
namespace fs = std::filesystem;

/// Turn CUDA failures into caller-visible load or inference errors.
void check_cuda(cudaError_t result) {
    if (result != cudaSuccess)
        throw std::runtime_error(std::string("Qwen4-MoE Edge CUDA error: ") +
                                 cudaGetErrorString(result));
}

/// Reject an engine built for a different local GPU or CUDA/TensorRT runtime.
void validate_target(const nlohmann::json& target) {
    utsname host{};
    if (uname(&host) != 0)
        throw std::runtime_error("Cannot identify Qwen4-MoE Edge runtime host");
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
            "Qwen4-MoE Edge bundle requires its build GPU and CUDA/TensorRT stack");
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
                throw std::runtime_error("Invalid Qwen4-MoE Edge artifact: " + name);
        }
        std::vector<std::string> required{"edge_llm/engine/tokenizer.json",
                                          "edge_llm/engine/tokenizer_config.json",
                                          "edge_llm/engine/chat_template.jinja"};
        required.insert(required.end(), {"edge_llm/checkpoint/config.json",
                                         "edge_llm/checkpoint/model.safetensors.index.json"});
        const bool onnx = marker.value("builder_route", "checkpoint") == "onnx";
        required.emplace_back(onnx ? "edge_llm/engine/embedding.safetensors"
                                   : "edge_llm/engine/multistage_config.json");
        if (marker.at("execution_variant") == "dflash")
            required.insert(required.end(), {"edge_llm/checkpoint/draft/config.json",
                                             "edge_llm/checkpoint/draft/model.safetensors",
                                             "edge_llm/engine/dflash2_selector.safetensors"});
        if (marker.at("execution_variant") != "autoregressive")
            required.insert(required.end(), {"edge_llm/engine/spec_base.engine",
                                             "edge_llm/engine/spec_draft.engine",
                                             "edge_llm/engine/base_config.json",
                                             "edge_llm/engine/draft_config.json"});
        else
            required.insert(required.end(),
                            {"edge_llm/engine/llm.engine", "edge_llm/engine/config.json"});
        if (marker.at("task") != "text_continuation") {
            if (!onnx)
                required.emplace_back("edge_llm/engine/visual/processor_config.json");
            for (const auto* name : {"visual.engine", "config.json", "preprocessor_config.json"})
                required.push_back(std::string("edge_llm/engine/visual/") + name);
        }
        for (const auto& name : required)
            if (!names.count(name) || bundle.find_section(name)->length == 0)
                throw std::runtime_error("Required Qwen4-MoE Edge artifact missing: " + name);
        std::string pattern = (fs::temp_directory_path() / "trtmc-qwen4_moe-edge-XXXXXX").string();
        if (!mkdtemp(pattern.data()))
            throw std::runtime_error("Cannot create Qwen4-MoE Edge artifact directory");
        root_ = pattern;
        try {
            for (const auto& name : names) {
                const auto destination = root_ / name;
                fs::create_directories(destination.parent_path());
                std::ofstream output(destination, std::ios::binary);
                bundle.copy_section(name, output);
                output.close();
                if (!output)
                    throw std::runtime_error("Cannot extract Qwen4-MoE Edge artifact: " + name);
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
        throw std::runtime_error("Cannot locate Qwen4-MoE family library");
    const auto path =
        fs::absolute(location.dli_fname).parent_path() / "libNvInfer_edgellm_plugin.so";
    std::unique_ptr<void, CloseLibrary> plugin(
        dlopen(path.c_str(), RTLD_NOW | RTLD_GLOBAL | RTLD_NODELETE));
    if (!plugin)
        throw std::runtime_error("Cannot load CMake-installed Edge plugin: " +
                                 std::string(dlerror()));
    using Initialize = bool (*)(void*, const char*);
    auto initialize = reinterpret_cast<Initialize>(dlsym(plugin.get(), "initEdgellmPlugins"));
    auto* logger = static_cast<nvinfer1::ILogger*>(&trt_edgellm::TrtLogger::instance());
    if (!initialize || !initialize(logger, ""))
        throw std::runtime_error("Cannot initialize Qwen4-MoE Edge plugin");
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

/// Delegate ordinary text and conditioned generation to the pinned Edge runtime.
std::unique_ptr<trt_edgellm::rt::LLMInferenceRuntime>
make_runtime(const Artifacts& artifacts, const nlohmann::json& marker, cudaStream_t stream) {
    using Runtime = trt_edgellm::rt::LLMInferenceRuntime;
    trt_edgellm::rt::DeploymentOptions options{};
    options.engineDir = artifacts.engine();
    options.checkpointDir = artifacts.checkpoint();
    if (marker.at("weight_format") == "nvfp4") {
        const char* config_name =
            marker.at("execution_variant") == "autoregressive" ? "config.json" : "base_config.json";
        std::ifstream source(fs::path(options.engineDir) / config_name);
        if (!source)
            throw std::runtime_error("Cannot open Qwen4 lexical engine configuration");
        const auto config = nlohmann::json::parse(source);
        options.pleConfig.residency = trt_edgellm::rt::PleResidency::kCACHED;
        options.pleConfig.cacheSlots = lexical_cache_slots(
            config.at("ple_pool"),
            marker.value("engine_max_input_length", marker.at("max_input_length").get<int32_t>()));
    }
    if (marker.at("task") != "text_continuation")
        options.multimodalEngineDir = (fs::path(artifacts.engine()) / "visual").string();
    if (marker.at("execution_variant") != "autoregressive") {
        const bool external = marker.at("execution_variant") == "dflash";
        if (external)
            options.draftCheckpointDir = (fs::path(artifacts.checkpoint()) / "draft").string();
        const int width =
            external ? marker.value("verify_nodes", 8) : marker.at("mtp_seq_len").get<int>();
        trt_edgellm::rt::SpecDecodeDraftingConfig drafting{};
        drafting.draftingStep = external ? 1 : width - 1;
        drafting.draftTopK = external ? marker.value("draft_top_k", 1) : 1;
        drafting.verifyTokens = width;
        options.draftingConfig = drafting;
    }
    int device;
    check_cuda(cudaStreamGetDevice(stream, &device));
    options.parallelConfig.devices = {device};
    return std::make_unique<Runtime>(std::move(options), stream);
}

class Model final : public api::IModel,
                    public api::ITextContinuation,
                    public api::IImagesTextToText,
                    public api::IVideoTextToText {
  public:
    Model(const BundleReader& bundle, const nlohmann::json& marker)
        : task_(bundle.info().task), artifacts_(bundle, marker), plugin_(load_plugin()),
          runtime_(make_runtime(artifacts_, marker, stream_.get())),
          generation_capacity_(marker.at("max_sequence_length").get<int>() -
                               decode_reserve(marker)),
          input_limit_(marker.at("max_input_length")), vocab_(marker.at("vocab_size")) {}
    ~Model() { cudaStreamSynchronize(stream_.get()); }
    const char* task() const noexcept override { return task_.c_str(); }
    std::vector<api::TaskInstance> task_bindings() override {
        auto text = api::bind<api::ITextContinuation>(*this, generation::option_schema(false));
        if (task_ == api::IImagesTextToText::kTask)
            return {text,
                    api::bind<api::IImagesTextToText>(*this, generation::option_schema(true))};
        if (task_ == api::IVideoTextToText::kTask)
            return {text, api::bind<api::IVideoTextToText>(*this, generation::option_schema(true))};
        return {text};
    }
    TextResult run(const api::TextContinuationRequest& input, api::ConfigView config) override {
        const auto opts = generation::parse_options(config, false);
        auto req = make_request(opts);
        if (const auto* prefix = std::get_if<std::string_view>(&input.prefix)) {
            req.requests.front().messages.push_back({"user", {{"text", std::string(*prefix)}}});
        } else {
            const auto ids = std::get<Span<const std::int32_t>>(input.prefix);
            if (opts.use_chat_template || ids.empty() ||
                ids.size() > static_cast<size_t>(input_limit_) ||
                std::any_of(ids.begin(), ids.end(),
                            [this](int id) { return id < 0 || id >= vocab_; }))
                throw std::invalid_argument("Invalid Qwen4 pre-tokenized prefix");
            req.maxGenerateLength = budget_for(static_cast<int>(ids.size()), opts);
            req.preTokenizedInputIds.emplace_back(ids.begin(), ids.end());
        }
        return execute(std::move(req), opts);
    }
    TextResult run(const api::ImagesTextToTextRequest& input, api::ConfigView config) override {
        const auto opts = generation::parse_options(config, true);
        return execute(media_request(input, opts), opts);
    }
    TextResult run(const api::VideoTextToTextRequest& input, api::ConfigView config) override {
        const auto opts = generation::parse_options(config, true);
        return execute(media_request(input, opts), opts);
    }

  private:
    int budget_for(int prompt, const generation::RunOptions& opts) const {
        if (prompt < 1 || prompt > input_limit_ || prompt >= generation_capacity_)
            throw std::invalid_argument("Qwen4 prompt exceeds Edge generation capacity");
        const int remaining = generation_capacity_ - prompt;
        const int budget = opts.max_new_tokens.value_or(std::min(128, remaining));
        if (budget > remaining)
            throw std::invalid_argument(
                "Qwen4 prompt and requested generation exceed Edge capacity");
        return budget;
    }
    TextResult execute(trt_edgellm::rt::LLMGenerationRequest req,
                       const generation::RunOptions& opts) {
        std::lock_guard<std::mutex> lock(mutex_);
        trt_edgellm::rt::LLMGenerationResponse response{};
        try {
            if (!runtime_->handleRequest(req, response, stream_.get()))
                throw std::runtime_error("Qwen4 Edge generation failed");
            check_cuda(cudaStreamSynchronize(stream_.get()));
        } catch (...) {
            cudaStreamSynchronize(stream_.get());
            throw;
        }
        if (response.outputIds.size() != 1 || response.outputTexts.size() != 1 ||
            response.inputTokenCounts.size() != 1 || response.finishReasons.size() != 1)
            throw std::runtime_error("Incomplete Qwen4 Edge response");
        if (std::getenv("TRTMC_QWEN4_SPEC_STATS") && !response.specVerifyCounts.empty())
            std::clog << "[qwen4-edge] verify_rounds=" << response.specVerifyCounts.front() << '\n';
        const auto prompt = response.inputTokenCounts.front();
        const int budget = budget_for(prompt, opts);
        const auto& ids = response.outputIds.front();
        const auto reason = response.finishReasons.front();
        if (ids.empty() || ids.size() > static_cast<size_t>(budget) ||
            (reason != trt_edgellm::rt::FinishReason::kEndId &&
             (reason != trt_edgellm::rt::FinishReason::kLength ||
              ids.size() != static_cast<size_t>(budget))))
            throw std::runtime_error("Incomplete Qwen4 Edge generation");
        return {std::move(response.outputTexts.front()), std::move(response.outputIds.front())};
    }
    std::string task_;
    Artifacts artifacts_;
    std::unique_ptr<void, CloseLibrary> plugin_;
    Stream stream_;
    std::unique_ptr<trt_edgellm::rt::LLMInferenceRuntime> runtime_;
    int generation_capacity_, input_limit_, vocab_;
    std::mutex mutex_;
};
} // namespace
ITask* create(const BundleReader& bundle) {
    const auto bytes = bundle.read_section("edge_llm.json");
    const auto marker = nlohmann::json::parse(bytes.begin(), bytes.end());
    validate_marker(marker, bundle.info());
    validate_target(marker.at("target"));
    return new Model(bundle, marker);
}
} // namespace trtmc::qwen4_moe::edge_llm
