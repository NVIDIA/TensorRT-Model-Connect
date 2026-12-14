/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/minimax_music3/runtime/geometry.h"

#include <array>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <map>
#include <random>
#include <unordered_map>

namespace {
using namespace trtmc;
using minimax_music3::Shape;
std::map<std::uintptr_t, std::size_t> device_buffers;
std::size_t allocations = 0;
bool includes(const void* ptr, std::size_t count) {
    auto address = reinterpret_cast<std::uintptr_t>(ptr);
    auto it = device_buffers.upper_bound(address);
    if (it == device_buffers.begin())
        return false;
    --it;
    const auto offset = address - it->first;
    return offset <= it->second && count <= it->second - offset;
}
void require(bool ok, const char* reason) {
    if (!ok)
        throw std::runtime_error(reason);
}
} // namespace

// Host-backed device storage exercises the production bind/copy path without a CUDA device.
extern "C" cudaError_t CUDARTAPI cudaMalloc(void** ptr, size_t count) {
    *ptr = std::malloc(count);
    if (!*ptr)
        return cudaErrorMemoryAllocation;
    ++allocations;
    device_buffers[reinterpret_cast<std::uintptr_t>(*ptr)] = count;
    return cudaSuccess;
}
extern "C" cudaError_t CUDARTAPI cudaFree(void* ptr) {
    device_buffers.erase(reinterpret_cast<std::uintptr_t>(ptr));
    std::free(ptr);
    return cudaSuccess;
}
extern "C" cudaError_t CUDARTAPI cudaMemsetAsync(void* ptr, int value, size_t count, cudaStream_t) {
    if (!includes(ptr, count))
        return cudaErrorInvalidValue;
    std::memset(ptr, value, count);
    return cudaSuccess;
}
extern "C" cudaError_t CUDARTAPI cudaMemcpyAsync(void* dst, const void* src, size_t count,
                                                 cudaMemcpyKind kind, cudaStream_t) {
    if (kind != cudaMemcpyDeviceToDevice || !includes(dst, count) || !includes(src, count))
        return cudaErrorInvalidValue;
    std::memcpy(dst, src, count);
    return cudaSuccess;
}
extern "C" cudaError_t CUDARTAPI cudaStreamSynchronize(cudaStream_t) {
    return cudaSuccess;
}

namespace {
class Words final : public ITokenizer {
  public:
    mutable int calls = 0;
    std::vector<int32_t> ids{1, 2, 3};
    std::size_t max_input_bytes_per_token() const noexcept override { return 64; }
    std::vector<int32_t> encode(const std::string&, std::size_t) const override {
        ++calls;
        return ids;
    }
    std::string decode(const std::vector<int32_t>&) const override { return {}; }
    int32_t id_for_token(std::string_view) const override { return -1; }
    std::string token_for_id(int32_t) const override { return {}; }
};
class Stage final : public ITrtModule {
  public:
    std::map<std::string, TensorInfo> bindings;
    std::string faulty;
    enum class Fault { shape, type, nil, alignment, missing };
    Fault fault = Fault::shape;
    int calls = 0;
    float conditioned_depth = 0.F;
    std::vector<float> diffusion_noise;
    float waveform_first = 0.25F;
    void add(std::string name, bool input, Shape shape, DType type = DType::kFloat32) {
        bindings[name] = {name, std::move(shape), type, input};
    }
    TensorMap forward(const TensorMap& inputs) override {
        ++calls;
        if (inputs.count("timestep")) {
            const auto* latents = static_cast<const float*>(inputs.at("latents").data);
            diffusion_noise.push_back(latents[0]);
        }
        if (auto it = inputs.find("hidden_states"); it != inputs.end()) {
            const auto* values = static_cast<const float*>(it->second.data);
            conditioned_depth = values[2];
        }
        TensorMap results;
        for (const auto& [key, item] : bindings) {
            if (item.is_input || key.rfind("present_", 0) == 0)
                continue;
            auto& floats = contents_[calls % contents_.size()][key];
            const auto size = minimax_music3::checked_bytes(item.shape, item.dtype) / sizeof(float);
            floats.assign(size, 0.F);
            if (key == "logits" && size > minimax_music3::kAudioCodeOffset)
                floats[minimax_music3::kAudioCodeOffset] = 100.F;
            if (key == "depth_hidden")
                std::fill(floats.begin(), floats.end(), static_cast<float>(calls));
            if (key == "waveform") {
                std::fill(floats.begin(), floats.begin() + size / 2, 0.25F);
                std::fill(floats.begin() + size / 2, floats.end(), -0.25F);
                floats.front() = waveform_first;
            }
            results[key] = {floats.data(), item.shape, item.dtype};
            if (faulty == key) {
                if (fault == Fault::shape)
                    std::reverse(results[key].shape.begin(), results[key].shape.end());
                if (fault == Fault::shape && results[key].shape == item.shape)
                    results[key].shape.push_back(1);
                if (fault == Fault::type)
                    results[key].dtype = DType::kInt32;
                if (fault == Fault::nil)
                    results[key].data = nullptr;
                if (fault == Fault::alignment)
                    results[key].data = static_cast<char*>(results[key].data) + 1;
                if (fault == Fault::missing)
                    results.erase(key);
            }
        }
        return results;
    }
    std::vector<TensorInfo> info(bool input) const {
        std::vector<TensorInfo> list;
        for (const auto& [key, item] : bindings)
            if (item.is_input == input)
                list.push_back(item);
        return list;
    }
    std::vector<TensorInfo> input_info() const override { return info(true); }
    std::vector<TensorInfo> output_info() const override { return info(false); }
    bool has_input(const std::string& key) const override {
        auto it = bindings.find(key);
        return it != bindings.end() && it->second.is_input;
    }
    bool has_output(const std::string& key) const override {
        auto it = bindings.find(key);
        return it != bindings.end() && !it->second.is_input;
    }
    DType tensor_dtype(const std::string& key) const override { return bindings.at(key).dtype; }
    Shape tensor_shape(const std::string& key) const override { return bindings.at(key).shape; }
    void bind_external(const std::string& key, void* ptr) override {
        const auto& binding = bindings.at(key);
        const auto it = device_buffers.find(reinterpret_cast<std::uintptr_t>(ptr));
        require(it != device_buffers.end() &&
                    it->second == minimax_music3::checked_bytes(binding.shape, binding.dtype),
                "external binding capacity differs from its declared tensor");
    }
    void bind_external(const std::string& key, void* ptr, const Shape&) override {
        bind_external(key, ptr);
    }
    bool ok() const override { return true; }
    DeviceTensorMap forward_device(const DeviceTensorMap&) override { return {}; }
    void forward_device_async(const DeviceTensorMap&) override {}
    void forward_async(const TensorMap&) override {}
    void sync() override {}
    cudaStream_t stream() const override { return nullptr; }
    void enable_cuda_graph() override {}
    bool cuda_graph_active() const override { return false; }
    bool cuda_graph_captured() const override { return false; }
    int32_t profile_idx() const override { return 0; }
    Shape input_profile_shape(const std::string& key, int32_t,
                              ProfileShapeSelector) const override {
        return tensor_shape(key);
    }
    int32_t optimization_profile_count() const override { return 1; }
    void* device_ptr(const std::string&) const override { return nullptr; }
    int32_t input_rank(const std::string& key) const override {
        return static_cast<int32_t>(tensor_shape(key).size());
    }
    bool input_is_dynamic(const std::string&) const override { return false; }
    void reset_execution_context() override {}
    void set_timing_label(std::string) override {}
    void keep_alive(std::shared_ptr<void>) override {}

  private:
    std::array<std::map<std::string, std::vector<float>>, 2> contents_;
};

struct Fixture {
    std::shared_ptr<Words> words = std::make_shared<Words>();
    MinimaxMusic3Config config;
    MinimaxMusic3Engines nets;
    Stage *lm, *depth, *encoder, *dit, *vocoder;
    explicit Fixture(int32_t rows = 8, int32_t window = 1) {
        auto make = [](auto& owner) {
            auto stage = std::make_unique<Stage>();
            auto* ptr = stage.get();
            owner = std::move(stage);
            return ptr;
        };
        lm = make(nets.language_model);
        depth = make(nets.depth_decoder);
        encoder = make(nets.condition_encoder);
        dit = make(nets.dit);
        vocoder = make(nets.vocoder);
        config.language_model_layers = 2;
        config.language_model_hidden_size = 2;
        config.language_model_kv_width = 2;
        config.num_codebooks = config.condition_streams = 2;
        config.num_residual_codebooks = 1;
        config.audio_vocab_size = 4;
        config.frame_hidden_width = 4;
        config.condition_dim = 2;
        config.latent_channels = 1;
        config.chunk_latent_length = config.chunk_frames = config.chunk_hop = window;
        config.crop_left_latent = config.crop_right_latent = 0;
        config.latent_hop_length = 2;
        config.latent_resample_ratio = 1;
        config.max_audio_frames = config.max_frames = 1;
        config.default_inference_steps = 1;
        config.top_k = 1;
        config.guidance_scale = 1.7F;
        config.language_model_vocab_size = minimax_music3::kAudioCodeOffset + 1;
        lm->add("token_id", true, {1}, DType::kInt32);
        lm->add("position_id", true, {1}, DType::kInt32);
        lm->add("input_embed", true, {1, 2});
        lm->add("use_input_embed", true, {1});
        lm->add("attention_mask", true, {1, rows + 1});
        lm->add("hidden_state", false, {1, 2});
        lm->add("logits", false, {1, config.language_model_vocab_size});
        for (int i = 0; i < 2; ++i)
            for (const char* kv : {"k_", "v_"}) {
                const auto suffix = std::string(kv) + std::to_string(i);
                lm->add("cache_" + suffix, true, {rows, 2});
                lm->add("present_" + suffix, false, {1, 2});
            }
        depth->add("lm_hidden", true, {1, 1, 2});
        depth->add("codes", true, {1, 2}, DType::kInt32);
        depth->add("logits", false, {1, 1, 4});
        depth->add("depth_hidden", false, {1, 1, 2});
        depth->add("frame_embed", false, {1, 1, 2});
        encoder->add("hidden_states", true, {1, window, 4});
        encoder->add("condition", false, {1, window, 2});
        dit->add("latents", true, {1, 1, window});
        dit->add("condition", true, {1, window, 2});
        dit->add("timestep", true, {1, 1, 1});
        dit->add("velocity", false, {1, 1, window});
        vocoder->add("latents", true, {1, 1, window});
        vocoder->add("waveform", false, {1, 2, window * 2});
    }
    auto pipeline() {
        return std::make_unique<MinimaxMusic3TextToMusicPipeline>(std::move(nets), config, words);
    }
};
template <class F>
void reject(F call) {
    bool failed = false;
    try {
        call();
    } catch (const std::runtime_error&) {
        failed = true;
    }
    require(failed, "invalid engine accepted");
}
void check_frame_budget() {
    // Three prompt tokens leave exactly 129 frame positions.
    Fixture f(132, 129);
    f.config.max_audio_frames = f.config.max_frames = 129;
    auto model = f.pipeline();
    const auto bindings = model->task_bindings();
    const auto limit =
        internal::config_get<std::int64_t>({}, bindings.at(0).fields, "max_new_tokens");
    require(limit == 128, "omitted acoustic frame budget differs from generate-audio");
    const internal::ConfigEntry use_max[] = {{"max_new_tokens", std::int64_t{0}}};
    const internal::ConfigEntry two[] = {{"max_new_tokens", std::int64_t{2}}};
    require(model->run({"lyrics"}, {}).samples.size() == 128 * 4,
            "omission must select 128 frames");
    require(model->run({"lyrics"}, use_max).samples.size() == 129 * 4,
            "explicit zero selects the bundle limit");
    f.words->ids.push_back(4);
    const auto prior = f.lm->calls;
    bool overflow = false;
    try {
        (void)model->run({"lyrics"}, use_max);
    } catch (const internal::ConfigError&) {
        overflow = true;
    }
    require(overflow && f.lm->calls == prior, "overcommitted cache reached inference");
    require(model->run({"lyrics"}, two).samples.size() == 8,
            "explicit frame budget or recovery failed");
}

void run() {
    check_frame_budget();
    const auto invalid = [](auto mutate) {
        Fixture f;
        mutate(f);
        auto before = allocations;
        reject([&] { (void)f.pipeline(); });
        require(before == allocations, "plan validation must precede CUDA allocations");
    };
    invalid([](auto& f) { f.lm->bindings.at("cache_v_1").shape = {16, 1}; });
    invalid([](auto& f) { f.lm->bindings.at("present_v_1").dtype = DType::kBFloat16; });
    invalid([](auto& f) { f.lm->bindings.at("cache_k_0").shape = {INT64_MAX, INT64_MAX}; });
    invalid([](auto& f) { f.lm->bindings.erase("present_k_0"); });
    invalid([](auto& f) { f.lm->bindings.at("attention_mask").shape = {}; });
    invalid([](auto& f) { f.depth->bindings.at("depth_hidden").shape = {1, 2, 1}; });
    invalid([](auto& f) { f.encoder->bindings.at("condition").dtype = DType::kBFloat16; });
    invalid([](auto& f) { f.dit->bindings.at("velocity").is_input = true; });
    invalid([](auto& f) { f.vocoder->bindings.at("waveform").shape = {1, 1, 4}; });
    invalid([](auto& f) { f.config.crop_left_latent = f.config.crop_right_latent = INT32_MAX; });
    Fixture f;
    auto p = f.pipeline();
    const auto bindings = p->task_bindings();
    require(bindings.size() == 1 && bindings[0].key.id == internal::ITextToAudio::kTask &&
                bindings[0].key.major == 1 && bindings[0].key.minor == 0 &&
                bindings[0].implementation == static_cast<internal::ITextToAudio*>(p.get()),
            "family does not expose the live text-to-audio implementation");
    constexpr std::size_t half = 2 * 1024 * 1024;
    const std::string large(2 * half + 1, 'x');
    const std::string_view source(large);
    const internal::ConfigEntry caption[] = {{"description", source.substr(half)}};
    bool rejected_before_inference = false;
    try {
        (void)p->run({source.substr(0, half)}, caption);
    } catch (const internal::ConfigError&) {
        rejected_before_inference = true;
    }
    require(rejected_before_inference && f.words->calls == 0 && f.lm->calls == 0 &&
                f.depth->calls == 0 && f.encoder->calls == 0 && f.dit->calls == 0 &&
                f.vocoder->calls == 0,
            "oversized combined lyrics and caption reached the tokenizer or an engine");
    const std::string too_wide(8192, 'x');
    const auto rejects_before_encode = [&](auto&& invoke) {
        try {
            invoke();
        } catch (const internal::ConfigError&) {
            return f.words->calls == 0 && f.lm->calls == 0;
        }
        return false;
    };
    require(rejects_before_encode([&] { (void)p->run({too_wide}, {}); }) &&
                rejects_before_encode([&] { (void)p->generate_audio(too_wide, {}); }) &&
                rejects_before_encode([&] { (void)p->generate_audio(large, {}); }),
            "both entry points must reject oversized prompts before BPE");
    const auto call = [&] { return p->run({"[verse] x"}, {}); };
    f.words->ids.assign(1024, 1);
    bool too_many_tokens = false;
    try {
        (void)call();
    } catch (const internal::ConfigError&) {
        too_many_tokens = true;
    }
    require(too_many_tokens && f.lm->calls == 0 && f.depth->calls == 0 && f.encoder->calls == 0 &&
                f.dit->calls == 0 && f.vocoder->calls == 0,
            "prompt exceeding the real decoder cache reached inference");
    f.words->ids = {1, 2, 3};
    // Text following a leading structure tag is removed by the trained formatter.
    require(!p->run({"[verse] " + too_wide}, {}).samples.empty(),
            "source bounds must use the retained prompt when estimating tokens");
    const auto result = call();
    require(result.samples == std::vector<float>{.25F, -.25F, .25F, -.25F} && result.channels == 2,
            "five-stage provider must produce exact interleaved samples");
    require(f.encoder->conditioned_depth == static_cast<float>(f.depth->calls - 1),
            "condition encoder must observe the last depth state before frame embedding");
    for (float bad :
         {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()}) {
        f.vocoder->waveform_first = bad;
        reject([&] { (void)call(); });
        f.vocoder->waveform_first = 0.25F;
        require(call().samples == result.samples, "nonfinite audio poisoned the following request");
    }
    for (const std::int64_t seed : {-2, -1, 0}) {
        const internal::ConfigEntry option[] = {{"seed", seed}};
        f.dit->diffusion_noise.clear();
        require(!p->run({"[verse] x"}, option).samples.empty(), "seeded call failed");
        std::mt19937_64 expected_rng(static_cast<std::uint64_t>(seed));
        std::normal_distribution<float> normal(0.F, 1.F);
        require(!f.dit->diffusion_noise.empty() &&
                    f.dit->diffusion_noise.front() == normal(expected_rng),
                "the first diffusion window must use the original signed seed modulo 2^64");
    }
    for (auto [stage, name] :
         std::vector<std::pair<Stage*, std::string>>{{f.lm, "logits"},
                                                     {f.lm, "hidden_state"},
                                                     {f.depth, "logits"},
                                                     {f.depth, "depth_hidden"},
                                                     {f.depth, "frame_embed"},
                                                     {f.encoder, "condition"},
                                                     {f.dit, "velocity"},
                                                     {f.vocoder, "waveform"}}) {
        stage->faulty = name;
        for (auto fault : {Stage::Fault::shape, Stage::Fault::type, Stage::Fault::nil,
                           Stage::Fault::alignment, Stage::Fault::missing}) {
            stage->fault = fault;
            reject([&] { (void)call(); });
        }
        stage->faulty.clear();
        require(call().samples == result.samples, "failed stage poisoned subsequent requests");
    }
}
} // namespace
int main() {
    try {
        run();
        require(device_buffers.empty(), "device storage leaked");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
