/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/hunyuan/runtime/edge_llm/adapter.h"

#include "families/hunyuan/runtime/edge_llm/request.h"
#include "families/hunyuan/runtime/edge_llm/tokenizer.h"
#include "families/hunyuan/runtime/metadata.h"
#include "trtmc/internal/model.h"

#include <NvInferRuntime.h>
#include <algorithm>
#include <cstdlib>
#include <cuda_runtime_api.h>
#include <dlfcn.h>
#ifdef TRTMC_HUNYUAN_EDGE_012
#include <tensorrt_edgellm/chatTemplate/chatTemplate.h>
#include <tensorrt_edgellm/common/trtInterop.h>
#include <tensorrt_edgellm/runtime/llmInferenceRuntime.h>
#include <tensorrt_edgellm/runtime/streaming.h>
#else
#include <edgellm/cpp/chatTemplate/chatTemplate.h>
#include <edgellm/cpp/common/logger.h>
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
#include <vector>

namespace trtmc::hunyuan::edge_llm {
namespace {
namespace fs = std::filesystem;

#ifdef TRTMC_HUNYUAN_EDGE_PATCH_1
constexpr const char* kRelease = "0.12.1";
constexpr const char* kRevision = "23aa9e4da4a549f15cf0357e0ab1b1d26071132e";
#elif defined(TRTMC_HUNYUAN_EDGE_012)
constexpr const char* kRelease = "0.12.0";
constexpr const char* kRevision = "513dcd18291e587c80928911a480761352f3c2d8";
#else
constexpr const char* kRevision = "95515c2f87fba8982db5a519f9022277667b3cc9";
#endif

/// Turn CUDA failures into caller-visible load or inference errors.
void check_cuda(cudaError_t result) {
    if (result != cudaSuccess)
        throw std::runtime_error(std::string("Hunyuan Edge CUDA error: ") +
                                 cudaGetErrorString(result));
}

/// Reject an engine built for a different local GPU or CUDA/TensorRT runtime.
void validate_target(const nlohmann::json& target) {
    utsname host{};
    if (uname(&host) != 0)
        throw std::runtime_error("Cannot identify Hunyuan Edge runtime host");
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
            "Hunyuan Edge bundle requires its build GPU and CUDA/TensorRT stack");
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
                throw std::runtime_error("Invalid Hunyuan Edge artifact: " + name);
        }
        std::vector<std::string> required_files{
            "edge_llm/engine/tokenizer.json", "edge_llm/engine/tokenizer_config.json",
            "edge_llm/engine/chat_template.jinja", "edge_llm/checkpoint/config.json"};
        required_files.push_back("edge_llm/engine/llm.engine");
        required_files.push_back("edge_llm/engine/config.json");
        for (const auto& required : required_files)
            if (!names.count(required) || bundle.find_section(required)->length == 0)
                throw std::runtime_error(std::string("Required Hunyuan Edge artifact missing: ") +
                                         required);
        std::string pattern = (fs::temp_directory_path() / "trtmc-hunyuan-edge-XXXXXX").string();
        if (!mkdtemp(pattern.data()))
            throw std::runtime_error("Cannot create Hunyuan Edge artifact directory");
        root_ = pattern;
        try {
            for (const auto& name : names) {
                const auto destination = root_ / name;
                fs::create_directories(destination.parent_path());
                std::ofstream output(destination, std::ios::binary);
                bundle.copy_section(name, output);
                output.close();
                if (!output)
                    throw std::runtime_error("Cannot extract Hunyuan Edge artifact: " + name);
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
        throw std::runtime_error("Cannot locate Hunyuan family library");
    const auto path =
        fs::absolute(location.dli_fname).parent_path() / "libNvInfer_edgellm_plugin.so";
    std::unique_ptr<void, CloseLibrary> plugin(
        dlopen(path.c_str(), RTLD_NOW | RTLD_GLOBAL | RTLD_NODELETE));
    if (!plugin)
        throw std::runtime_error("Cannot load CMake-installed Edge plugin: " +
                                 std::string(dlerror()));
    using Initialize = bool (*)(void*, const char*);
    auto initialize = reinterpret_cast<Initialize>(dlsym(plugin.get(), "initEdgellmPlugins"));
#ifdef TRTMC_HUNYUAN_EDGE_012
    auto* logger = static_cast<nvinfer1::ILogger*>(&trt_edgellm::TrtLogger::instance());
#else
    auto* logger = static_cast<nvinfer1::ILogger*>(&trt_edgellm::gLogger);
#endif
    if (!initialize || !initialize(logger, ""))
        throw std::runtime_error("Cannot initialize Hunyuan Edge plugin");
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

/// Read tokenizer policy using the same bundle byte parser as other family metadata.
std::string bundle_raw_prefix(const BundleReader& bundle) {
    const auto bytes = bundle.read_section("edge_llm/engine/tokenizer_config.json");
    const auto tokenizer = bundle.read_section("edge_llm/engine/tokenizer.json");
    return raw_prompt_prefix(nlohmann::json::parse(bytes.begin(), bytes.end()),
                             nlohmann::json::parse(tokenizer.begin(), tokenizer.end()));
}

/// Use the pinned runtime's complete autoregressive implementation.
std::unique_ptr<trt_edgellm::rt::LLMInferenceRuntime>
make_runtime(const Artifacts& artifacts, const nlohmann::json&, cudaStream_t stream) {
    using Runtime = trt_edgellm::rt::LLMInferenceRuntime;
    return std::make_unique<Runtime>(artifacts.engine(), "",
                                     std::unordered_map<std::string, std::string>{}, stream,
                                     trt_edgellm::rt::ContextCacheConfig{}, artifacts.checkpoint());
}

/// Render the unchanged provider template when family-owned preprocessing is needed.
std::unique_ptr<trt_edgellm::chat_template::ChatTemplate>
make_input_template(const Artifacts& artifacts, const InputTokenizer* tokenizer) {
    if (!tokenizer)
        return {};
    auto renderer = std::make_unique<trt_edgellm::chat_template::ChatTemplate>();
    if (!renderer->load(artifacts.engine(), tokenizer->idToPiece(tokenizer->getBosId(), false),
                        tokenizer->idToPiece(tokenizer->getEosId(), false)))
        throw std::runtime_error("Cannot load Hunyuan Edge input chat template");
    return renderer;
}

int checkpoint_vocabulary(const BundleReader& bundle) {
    const auto bytes = bundle.read_section("edge_llm/checkpoint/config.json");
    const auto value =
        metadata_int32(nlohmann::json::parse(bytes.begin(), bytes.end()), "vocab_size");
    if (value <= 0)
        throw std::runtime_error("Hunyuan Edge requires a positive checkpoint vocabulary");
    return value;
}

/// Thin persistent Edge API adapter; serialization prevents concurrent use of Edge request state.
class EdgeTask final : public ITextGeneration,
                       public internal::IModel,
                       public internal::ITextContinuation {
  public:
    EdgeTask(const BundleReader& bundle, const nlohmann::json& marker, int capacity,
             int input_limit, int vocabulary)
        : artifacts_(bundle, marker), plugin_(load_plugin()),
          input_tokenizer_(make_input_tokenizer(artifacts_.engine())),
          input_template_(make_input_template(artifacts_, input_tokenizer_.get())),
          runtime_(make_runtime(artifacts_, marker, stream_.get())), capacity_(capacity),
          input_limit_(input_limit), raw_prefix_(bundle_raw_prefix(bundle)),
          vocabulary_(vocabulary), primary_(bundle.info().task) {}

    std::int32_t default_max_new_tokens() const override { return 128; }

    const char* task() const noexcept override { return primary_.c_str(); }
    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<internal::ITextContinuation>(*this, task_fields(false))};
    }
    TextResult run(const internal::TextContinuationRequest& input,
                   internal::ConfigView options) override {
        return continue_from(input.prefix, task_config(options, false));
    }

    /// Drain work from failed requests before destroying the runtime and its weight buffers.
    ~EdgeTask() override { cudaStreamSynchronize(stream_.get()); }

    /// Invoke Edge once; failures propagate without attempting native inference.
    TextResult generate(const std::string& prompt, const TextGenerationConfig& config) override {
        return continue_from(std::string_view{prompt}, config);
    }

  private:
    TextResult continue_from(const internal::TextSource& source,
                             const TextGenerationConfig& config) {
        auto request = make_task_request(source, config, default_max_new_tokens(), raw_prefix_,
                                         input_limit_, vocabulary_);
        std::lock_guard<std::mutex> lock(mutex_);
        if (input_tokenizer_ && std::holds_alternative<std::string_view>(source)) {
            trt_edgellm::rt::LLMGenerationRequest::FormattedRequest formatted;
            if (!input_template_->apply(
                    request.requests.front(), formatted,
                    trt_edgellm::chat_template::ChatTemplate::optionsFrom(request)))
                throw std::runtime_error("Cannot render Hunyuan Edge input request");
            request.preTokenizedInputIds = {
                input_tokenizer_->encode(formatted.formattedCompleteRequest, false)};
            if (request.preTokenizedInputIds.front().empty())
                throw std::invalid_argument("Hunyuan Edge input contains no model tokens");
        }
        const auto counts = runtime_->countPromptTokens(request);
        if (counts.size() != 1)
            throw std::runtime_error("Hunyuan Edge returned invalid prompt counts");
        validate_capacity(counts.front(), input_limit_, capacity_, request.maxGenerateLength);
        trt_edgellm::rt::LLMGenerationResponse response{};
        // Complete queued work before response/request storage is destroyed,
        // including exception paths in a persistent task.
        struct Drain {
            cudaStream_t stream;
            ~Drain() { cudaStreamSynchronize(stream); }
        } drain{stream_.get()};
        if (!runtime_->handleRequest(request, response, stream_.get()) ||
            response.outputIds.size() != 1 || response.outputTexts.size() != 1 ||
            response.outputIds.front().empty() ||
            response.outputIds.front().size() > static_cast<std::size_t>(request.maxGenerateLength))
            throw std::runtime_error("Hunyuan Edge generation failed");
        if (response.finishReasons.size() != 1 ||
            (response.finishReasons.front() != trt_edgellm::rt::FinishReason::kEndId &&
             response.finishReasons.front() != trt_edgellm::rt::FinishReason::kLength))
            throw std::runtime_error("Hunyuan Edge generation did not complete successfully");
        // This API does not expose per-request stage times; zero means unavailable.
        return {std::move(response.outputTexts.front()), std::move(response.outputIds.front())};
    }

  private:
    // Reverse destruction order keeps weights, plugin and stream alive throughout Edge teardown.
    Artifacts artifacts_;
    std::unique_ptr<void, CloseLibrary> plugin_;
    Stream stream_;
    std::unique_ptr<InputTokenizer> input_tokenizer_;
    std::unique_ptr<trt_edgellm::chat_template::ChatTemplate> input_template_;
    std::unique_ptr<trt_edgellm::rt::LLMInferenceRuntime> runtime_;
    int capacity_;
    int input_limit_;
    std::string raw_prefix_;
    int vocabulary_;
    std::string primary_;
    std::mutex mutex_;
};
} // namespace

bool accepts_release(const nlohmann::json& marker) {
    const auto& revision = marker.at("edge_revision");
#ifdef TRTMC_HUNYUAN_EDGE_012
    // External 0.12 SDK packages attest the release, not a Git checkout.
    return marker.at("edge_release") == kRelease && (revision.is_null() || revision == kRevision);
#else
    return revision == kRevision;
#endif
}

ITask* create(const BundleReader& bundle) {
    const auto bytes = bundle.read_section("edge_llm.json");
    const auto marker = nlohmann::json::parse(bytes.begin(), bytes.end());
    const auto capacity = metadata_int32(marker, "max_sequence_length");
    const auto input_limit = metadata_int32(marker, "max_input_length");
    if (marker.at("version") != 1 || !accepts_release(marker) || capacity <= 1 ||
        input_limit <= 0 || input_limit > capacity || marker.at("max_batch_size") != 1 ||
        marker.at("precision") != "fp16" || marker.at("weight_format") != "fp16" ||
        marker.at("execution_variant") != "autoregressive" || !marker.at("artifacts").is_array())
        throw std::runtime_error("Invalid Hunyuan Edge bundle contract");
    validate_target(marker.at("target"));
    return new EdgeTask(bundle, marker, capacity, input_limit, checkpoint_vocabulary(bundle));
}

} // namespace trtmc::hunyuan::edge_llm
