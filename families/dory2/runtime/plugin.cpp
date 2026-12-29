/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/dory2/runtime/gdp_kernels.h"
#include "families/dory2/runtime/sampler.h"
#include "families/dory2/runtime/tokenizer.h"
#include "trtmc/internal/model.h"
#include "trtmc/internal/text.h"
#include "trtmc/runtime/device_tensor.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"
#include "trtmc/task.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace trtmc::dory2 {
namespace {

using Json = nlohmann::json;
using Shape = std::vector<std::int64_t>;
constexpr auto kBF16 = DType::kBFloat16;
constexpr auto kFP32 = DType::kFloat32;

enum class LayerKind {
    kLinearAttention,
    kFullAttention,
    kMlp,
};

struct Config {
    std::int32_t vocab{0};
    std::int32_t hidden_size{0};
    std::vector<std::int32_t> eos_token_ids;
    std::int32_t max_length{0};
    std::int32_t max_prefill_chunk{1};
    std::vector<LayerKind> layer_types;
    std::int32_t n_input_layers{0};
    std::int32_t n_recurrent_layers{0};
    std::int32_t n_output_layers{0};
    std::int32_t n_recurrent_loops{1};
    std::int32_t num_key_value_heads{0};
    std::int32_t head_dim{0};
    Shape conv_shape;
    Shape state_shape;
};

std::vector<char> section(const BundleReader& bundle, std::string_view name) {
    const auto* entry = bundle.find_section(name);
    if (!entry || entry->length == 0)
        throw std::runtime_error("Dory2 bundle is missing section " + std::string(name));
    return bundle.read_section(name);
}

std::int32_t integer(const Json& value, std::int32_t low, std::int32_t high) {
    if (!value.is_number_integer() || value < low || value > high)
        throw std::runtime_error("Dory2 runtime.json integer is out of range");
    return value.get<std::int32_t>();
}

Config read_config(const BundleReader& reader) {
    const auto bytes = section(reader, "runtime.json");
    std::vector<std::unordered_set<std::string>> keys;
    const auto unique = [&](int, Json::parse_event_t event, Json& parsed) {
        if (event == Json::parse_event_t::object_start)
            keys.emplace_back();
        else if (event == Json::parse_event_t::object_end)
            keys.pop_back();
        else if (event == Json::parse_event_t::key &&
                 !keys.back().insert(parsed.get<std::string>()).second)
            throw std::runtime_error("Dory2 runtime.json repeats a key");
        return true;
    };
    const auto data = Json::parse(bytes.begin(), bytes.end(), unique);
    if (!data.is_object() || data.size() != 15U)
        throw std::runtime_error("Dory2 runtime.json has an unexpected field set");

    Config cfg{};
    cfg.vocab = integer(data.at("vocab_size"), 256, 262144);
    cfg.hidden_size = integer(data.at("hidden_size"), 1, 16384);

    const auto& eos_arr = data.at("eos_token_ids");
    if (!eos_arr.is_array() || eos_arr.empty())
        throw std::runtime_error("Dory2 runtime.json requires non-empty eos_token_ids");
    for (const auto& item : eos_arr)
        cfg.eos_token_ids.push_back(integer(item, 0, cfg.vocab - 1));

    cfg.max_length = integer(data.at("max_cache_length"), 2, 1048576);
    cfg.max_prefill_chunk = integer(data.at("max_prefill_chunk"), 1, cfg.max_length);

    const auto& layers = data.at("layer_types");
    if (!layers.is_array() || layers.size() < 3 || layers.size() > 256)
        throw std::runtime_error("Dory2 runtime.json has an invalid layer list");
    for (const auto& layer : layers) {
        if (layer == "linear_attention")
            cfg.layer_types.push_back(LayerKind::kLinearAttention);
        else if (layer == "full_attention")
            cfg.layer_types.push_back(LayerKind::kFullAttention);
        else if (layer == "mlp")
            cfg.layer_types.push_back(LayerKind::kMlp);
        else
            throw std::runtime_error("Dory2 runtime.json has an unknown layer type");
    }

    const auto num_layers = static_cast<std::int32_t>(cfg.layer_types.size());
    cfg.n_input_layers = integer(data.at("n_input_layers"), 1, num_layers);
    cfg.n_recurrent_layers = integer(data.at("n_recurrent_layers"), 1, num_layers);
    cfg.n_output_layers = integer(data.at("n_output_layers"), 1, num_layers);
    if (cfg.n_input_layers + cfg.n_recurrent_layers + cfg.n_output_layers != num_layers)
        throw std::runtime_error("Dory2 runtime.json block layer counts disagree with layer_types");

    cfg.n_recurrent_loops = integer(data.at("n_recurrent_loops"), 1, 16);
    cfg.num_key_value_heads = integer(data.at("num_key_value_heads"), 1, 256);
    cfg.head_dim = integer(data.at("head_dim"), 1, 512);

    const auto& conv = data.at("conv_shape");
    const auto& state = data.at("state_shape");
    if (!conv.is_array() || conv.size() != 2 || !state.is_array() || state.size() != 3)
        throw std::runtime_error("Dory2 runtime.json has invalid linear attention shapes");
    cfg.conv_shape = {integer(conv[0], 1, 7), integer(conv[1], 1, 1048576)};
    cfg.state_shape = {integer(state[0], 1, 256), integer(state[1], 1, 256),
                       integer(state[2], 1, 256)};

    if (!data.at("decoder_mode").is_string() ||
        data.at("decoder_mode").get<std::string>() != "modular_three_stage_dual_profile")
        throw std::runtime_error("Dory2 runtime.json has an unsupported decoder_mode");
    return cfg;
}

void cuda_check(cudaError_t status, const char* message) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(message) + ": " + cudaGetErrorString(status));
}

struct CacheTensor {
    std::string input;
    std::string output;
    DeviceTensor history;
    DeviceTensor present;
    bool aliased{false};
};

class StageCaches {
  public:
    StageCaches(const Config& cfg, std::int32_t begin_layer, std::int32_t end_layer) {
        const Shape kv_shape{1, cfg.num_key_value_heads, cfg.max_length, cfg.head_dim};
        for (std::int32_t layer = begin_layer; layer < end_layer; ++layer) {
            const auto kind = cfg.layer_types[static_cast<std::size_t>(layer)];
            if (kind == LayerKind::kFullAttention) {
                has_full_attention_ = true;
                add_aliased(layer, "k", kBF16, kv_shape);
                add_aliased(layer, "v", kBF16, kv_shape);
            } else if (kind == LayerKind::kLinearAttention) {
                add(layer, "conv", kBF16, cfg.conv_shape);
                add(layer, "state", kFP32, cfg.state_shape);
            }
        }
    }

    bool has_full_attention() const noexcept { return has_full_attention_; }
    std::size_t tensor_count() const noexcept { return tensors_.size(); }

    void bind_to(ITrtModule& module) {
        for (auto& t : tensors_) {
            module.bind_external(t.input, t.history.data());
            if (!t.aliased)
                module.bind_external(t.output, t.present.data());
        }
    }

    void validate_tensors(const ITrtModule& module) const {
        for (const auto& t : tensors_) {
            require_tensor(module, t.input, t.history.dtype(), t.history.shape(), true);
            const auto& out_shape = t.aliased ? t.history.shape() : t.present.shape();
            const auto out_dtype = t.aliased ? t.history.dtype() : t.present.dtype();
            require_tensor(module, t.output, out_dtype, out_shape, false);
        }
    }

    void reset(cudaStream_t stream) {
        for (auto& t : tensors_) {
            cuda_check(cudaMemsetAsync(t.history.data(), 0, t.history.nbytes(), stream),
                       "Dory2 cache reset failed");
        }
    }

    void advance(cudaStream_t stream) {
        for (auto& t : tensors_) {
            if (t.aliased)
                continue;
            cuda_check(cudaMemcpyAsync(t.history.data(), t.present.data(), t.present.nbytes(),
                                       cudaMemcpyDeviceToDevice, stream),
                       "Dory2 recurrent state update failed");
        }
    }

    static void require_tensor(const ITrtModule& module, const std::string& name, DType dtype,
                               const Shape& shape, bool input) {
        if (!(input ? module.has_input(name) : module.has_output(name)) ||
            module.tensor_dtype(name) != dtype || module.tensor_shape(name) != shape)
            throw std::runtime_error("Dory2 engine has invalid tensor " + name);
    }

    static void require_profile_input(const ITrtModule& module, const std::string& name,
                                      DType dtype, const Shape& min_shape, const Shape& max_shape) {
        if (!module.has_input(name) || module.tensor_dtype(name) != dtype ||
            module.input_profile_shape(name, module.profile_idx(), ProfileShapeSelector::kMin) !=
                min_shape ||
            module.input_profile_shape(name, module.profile_idx(), ProfileShapeSelector::kMax) !=
                max_shape)
            throw std::runtime_error("Dory2 engine profile disagrees with runtime.json at " + name);
    }

  private:
    void add(std::int32_t layer, const char* type, DType dtype, const Shape& shape) {
        const std::string suffix = std::string(type) + "_" + std::to_string(layer);
        tensors_.push_back({"cache_" + suffix, "present_" + suffix,
                            DeviceTensor::zeros(shape, dtype, nullptr),
                            DeviceTensor::zeros(shape, dtype, nullptr), false});
        if (!tensors_.back().history.ok() || !tensors_.back().present.ok())
            throw std::runtime_error("Dory2 could not allocate cache tensor " + suffix);
    }

    void add_aliased(std::int32_t layer, const char* type, DType dtype, const Shape& shape) {
        const std::string in_name = "cache_" + std::string(type) + "_" + std::to_string(layer);
        const std::string out_name = "cache_" + std::string(type) + "_out_" + std::to_string(layer);
        tensors_.push_back(
            {in_name, out_name, DeviceTensor::zeros(shape, dtype, nullptr), DeviceTensor(), true});
        if (!tensors_.back().history.ok())
            throw std::runtime_error("Dory2 could not allocate KV cache tensor " + in_name);
    }

    bool has_full_attention_{false};
    std::vector<CacheTensor> tensors_;
};

class Lease {
  public:
    explicit Lease(std::atomic<bool>& active) : active_(active) {
        if (active_.exchange(true))
            throw std::invalid_argument("Dory2 already has an active generation");
    }
    ~Lease() { active_.store(false); }
    Lease(const Lease&) = delete;
    Lease& operator=(const Lease&) = delete;

  private:
    std::atomic<bool>& active_;
};

class CudaEvent {
  public:
    CudaEvent() {
        cuda_check(cudaEventCreateWithFlags(&event_, cudaEventDisableTiming),
                   "Dory2 event creation failed");
    }
    ~CudaEvent() {
        if (event_ != nullptr)
            cudaEventDestroy(event_);
    }
    CudaEvent(const CudaEvent&) = delete;
    CudaEvent& operator=(const CudaEvent&) = delete;
    cudaEvent_t get() const noexcept { return event_; }

  private:
    cudaEvent_t event_{nullptr};
};

double milliseconds(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
        .count();
}

std::int32_t recurrent_cond_row(std::int32_t num_loops, std::int32_t loop) noexcept {
    return num_loops * (num_loops - 1) / 2 + loop;
}

class Pipeline final : public internal::IModel, public internal::ITextContinuation {
  public:
    explicit Pipeline(const FamilyContext& context)
        : cfg_(read_config(context.reader)), input_caches_(cfg_, 0, cfg_.n_input_layers),
          output_caches_(cfg_, cfg_.n_input_layers + cfg_.n_recurrent_layers,
                         static_cast<std::int32_t>(cfg_.layer_types.size())),
          input_h_buf_(
              DeviceTensor::zeros({cfg_.max_prefill_chunk, cfg_.hidden_size}, kBF16, nullptr)),
          state_buf_{
              DeviceTensor::zeros({cfg_.max_prefill_chunk, cfg_.hidden_size}, kBF16, nullptr),
              DeviceTensor::zeros({cfg_.max_prefill_chunk, cfg_.hidden_size}, kBF16, nullptr),
          } {
        if (!input_h_buf_.ok() || !state_buf_[0].ok() || !state_buf_[1].ok())
            throw std::runtime_error("Dory2 could not allocate activation scratch buffers");

        recurrent_caches_.reserve(static_cast<std::size_t>(cfg_.n_recurrent_loops));
        const std::int32_t rec_begin = cfg_.n_input_layers;
        const std::int32_t rec_end = rec_begin + cfg_.n_recurrent_layers;
        for (std::int32_t loop = 0; loop < cfg_.n_recurrent_loops; ++loop)
            recurrent_caches_.emplace_back(cfg_, rec_begin, rec_end);
        cuda_check(cudaStreamSynchronize(nullptr), "Dory2 cache allocation failed");

        const auto tokenizer_bytes = section(context.reader, "tokenizer.json");
        tokenizer_ = Tokenizer::create({tokenizer_bytes.data(), tokenizer_bytes.size()});
        if (tokenizer_->max_id() != cfg_.vocab - 1)
            throw std::runtime_error("Dory2 tokenizer vocab size disagrees with runtime.json");
        for (const auto eos : cfg_.eos_token_ids) {
            if (!tokenizer_->is_special(eos))
                throw std::runtime_error("Dory2 EOS token is not special in tokenizer.json");
        }

        initialize_gdp_kernels();

        load_stage(context, "input.plan", input_prefill_, input_decode_, "dory2 input");
        load_stage(context, "recurrent.plan", rec_prefill_, rec_decode_, "dory2 recurrent");
        load_stage(context, "output.plan", output_prefill_, output_decode_, "dory2 output");

        validate_stages();

        // Bind static cache and output addresses for input and output blocks once.
        input_caches_.bind_to(*input_prefill_);
        input_caches_.bind_to(*input_decode_);
        input_prefill_->bind_external("input_h", input_h_buf_.data());
        input_decode_->bind_external("input_h", input_h_buf_.data());

        output_caches_.bind_to(*output_prefill_);
        output_caches_.bind_to(*output_decode_);

        // Bind loop-0 caches initially so recurrent modules start with valid alias bindings.
        recurrent_caches_[0].bind_to(*rec_prefill_);
        recurrent_caches_[0].bind_to(*rec_decode_);

        fields_ = {
            {"max_new_tokens", internal::ConfigKind::I64, std::int64_t{32}, "Generation token cap"},
            {"num_loops", internal::ConfigKind::I64,
             static_cast<std::int64_t>(cfg_.n_recurrent_loops),
             "Recurrent loop depth (1..n_recurrent_loops)"},
            {"temperature", internal::ConfigKind::F64, 1.0,
             "Sampling temperature; zero selects greedy"},
            {"top_k", internal::ConfigKind::I64, std::int64_t{1},
             "Top-k sampling; zero selects the full vocabulary"},
            {"top_p", internal::ConfigKind::F64, 1.0, "Nucleus probability"},
            {"min_p", internal::ConfigKind::F64, 0.0, "Minimum relative probability"},
            {"seed", internal::ConfigKind::I64, std::int64_t{-1},
             "Sampling seed; negative uses random entropy"},
        };
    }

    ~Pipeline() override { sync_all_stages(); }

    const char* task() const noexcept override { return internal::ITextContinuation::kTask.data(); }

    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<internal::ITextContinuation>(*this, field_span())};
    }

    TextResult run(const internal::TextContinuationRequest& request,
                   internal::ConfigView supplied) override {
        const auto fields = field_span();
        internal::validate_config(fields, supplied);
        const auto integer_arg = [&](std::string_view field, std::int32_t low, std::int32_t high) {
            const auto value = *internal::config_get<std::int64_t>(supplied, fields, field);
            if (value < low || value > high)
                throw internal::ConfigError("Dory2 option out of range: " + std::string(field));
            return static_cast<std::int32_t>(value);
        };
        const auto number_arg = [&](std::string_view field, double high) {
            const auto value = *internal::config_get<double>(supplied, fields, field);
            if (!std::isfinite(value) || value < 0.0 || value > high)
                throw internal::ConfigError("Dory2 option out of range: " + std::string(field));
            return value;
        };

        const auto max_new = integer_arg("max_new_tokens", 1, cfg_.max_length - 1);
        const auto num_loops = integer_arg("num_loops", 1, cfg_.n_recurrent_loops);

        SamplingParams sampling;
        sampling.temperature = number_arg("temperature", std::numeric_limits<double>::max());
        sampling.top_k = integer_arg("top_k", 0, cfg_.vocab);
        sampling.top_p = number_arg("top_p", 1.0);
        sampling.min_p = number_arg("min_p", 1.0);
        sampling.seed = integer_arg("seed", -1, std::numeric_limits<std::int32_t>::max());
        sampling.eos_token_ids = cfg_.eos_token_ids;

        const auto budget = static_cast<std::size_t>(cfg_.max_length - max_new);
        Lease lease(active_);

        std::vector<std::int32_t> prompt;
        if (const auto* text = std::get_if<std::string_view>(&request.prefix)) {
            prompt = tokenizer_->encode(*text, budget);
        } else {
            const auto tokens = std::get<Span<const std::int32_t>>(request.prefix);
            if (tokens.size() > budget)
                throw std::invalid_argument("Dory2 prompt exceeds the context budget");
            if (!tokens.empty()) {
                if (tokens.data() == nullptr)
                    throw std::invalid_argument("Dory2 token prefix has no data");
                prompt.assign(tokens.begin(), tokens.end());
            }
        }
        if (prompt.empty())
            throw std::invalid_argument("Dory2 requires a non-empty prompt");
        if (std::any_of(prompt.begin(), prompt.end(),
                        [&](std::int32_t id) { return id < 0 || id >= cfg_.vocab; }))
            throw std::invalid_argument("Dory2 prompt contains an invalid token ID");

        return generate(prompt, max_new, num_loops, sampling);
    }

  private:
    Span<const internal::ConfigField> field_span() const noexcept {
        return {fields_.data(), fields_.size()};
    }

    static void load_stage(const FamilyContext& context, std::string_view plan_name,
                           std::unique_ptr<ITrtModule>& prefill_out,
                           std::unique_ptr<ITrtModule>& decode_out, const std::string& label) {
        const auto plan = section(context.reader, plan_name);
        auto modules = context.backend.create_dual_profile_modules(plan.data(), plan.size(), {});
        if (!modules.prefill || !modules.prefill->ok() || !modules.decode || !modules.decode->ok())
            throw std::runtime_error("Dory2 could not load dual-profile engine " +
                                     std::string(plan_name));
        prefill_out = std::move(modules.prefill);
        decode_out = std::move(modules.decode);
        prefill_out->set_timing_label(label + " prefill");
        decode_out->set_timing_label(label + " decode");
    }

    void validate_stages() const {
        const std::int64_t h = cfg_.hidden_size;
        const std::int64_t max_chunk = cfg_.max_prefill_chunk;

        // 1. Input block
        const std::size_t in_extra = input_caches_.has_full_attention() ? 3U : 1U;
        for (const auto& [mod, rows] : std::vector<std::pair<const ITrtModule*, std::int64_t>>{
                 {input_prefill_.get(), max_chunk}, {input_decode_.get(), 1}}) {
            if (mod->input_info().size() != input_caches_.tensor_count() + in_extra ||
                mod->output_info().size() != input_caches_.tensor_count() + 1U)
                throw std::runtime_error("Dory2 input engine tensor count disagrees with runtime");
            StageCaches::require_profile_input(*mod, "token_id", DType::kInt32, {1}, {rows});
            if (input_caches_.has_full_attention()) {
                StageCaches::require_tensor(*mod, "cache_write_idx", DType::kInt32, {1}, true);
                StageCaches::require_tensor(*mod, "kv_len", DType::kInt32, {1}, true);
            }
            StageCaches::require_tensor(*mod, "input_h", kBF16, {rows, h}, false);
            input_caches_.validate_tensors(*mod);
        }

        // 2. Recurrent block
        const auto& rec0 = recurrent_caches_[0];
        const std::size_t rec_extra = rec0.has_full_attention() ? 6U : 4U;
        for (const auto& [mod, rows] : std::vector<std::pair<const ITrtModule*, std::int64_t>>{
                 {rec_prefill_.get(), max_chunk}, {rec_decode_.get(), 1}}) {
            if (mod->input_info().size() != rec0.tensor_count() + rec_extra ||
                mod->output_info().size() != rec0.tensor_count() + 1U)
                throw std::runtime_error(
                    "Dory2 recurrent engine tensor count disagrees with runtime");
            StageCaches::require_profile_input(*mod, "state", kBF16, {1, h}, {rows, h});
            StageCaches::require_profile_input(*mod, "input_h", kBF16, {1, h}, {rows, h});
            StageCaches::require_tensor(*mod, "cond_row", DType::kInt32, {1}, true);
            StageCaches::require_tensor(*mod, "is_reentry", DType::kInt32, {1}, true);
            if (rec0.has_full_attention()) {
                StageCaches::require_tensor(*mod, "cache_write_idx", DType::kInt32, {1}, true);
                StageCaches::require_tensor(*mod, "kv_len", DType::kInt32, {1}, true);
            }
            StageCaches::require_tensor(*mod, "new_state", kBF16, {rows, h}, false);
            rec0.validate_tensors(*mod);
        }

        // 3. Output block
        const std::size_t out_extra = output_caches_.has_full_attention() ? 4U : 2U;
        for (const auto& [mod, rows] : std::vector<std::pair<const ITrtModule*, std::int64_t>>{
                 {output_prefill_.get(), max_chunk}, {output_decode_.get(), 1}}) {
            if (mod->input_info().size() != output_caches_.tensor_count() + out_extra ||
                mod->output_info().size() != output_caches_.tensor_count() + 1U)
                throw std::runtime_error("Dory2 output engine tensor count disagrees with runtime");
            StageCaches::require_profile_input(*mod, "state", kBF16, {1, h}, {rows, h});
            StageCaches::require_tensor(*mod, "cond_row", DType::kInt32, {1}, true);
            if (output_caches_.has_full_attention()) {
                StageCaches::require_tensor(*mod, "cache_write_idx", DType::kInt32, {1}, true);
                StageCaches::require_tensor(*mod, "kv_len", DType::kInt32, {1}, true);
            }
            StageCaches::require_tensor(*mod, "logits", kFP32, {1, cfg_.vocab}, false);
            output_caches_.validate_tensors(*mod);
        }
    }

    void sync_all_stages() noexcept {
        for (ITrtModule* mod : {input_prefill_.get(), input_decode_.get(), rec_prefill_.get(),
                                rec_decode_.get(), output_prefill_.get(), output_decode_.get()}) {
            if (mod != nullptr)
                (void)cudaStreamSynchronize(mod->stream());
        }
    }

    void handoff_stream(cudaStream_t from_stream, cudaStream_t to_stream) {
        if (from_stream == to_stream)
            return;
        cuda_check(cudaEventRecord(handoff_event_.get(), from_stream), "Dory2 event record failed");
        cuda_check(cudaStreamWaitEvent(to_stream, handoff_event_.get(), 0),
                   "Dory2 stream wait failed");
    }

    void step_chunk(const std::int32_t* tokens, std::int32_t count, std::int32_t num_loops,
                    std::vector<float>& logits, bool read_logits) {
        if (count <= 0 || count > cfg_.max_prefill_chunk || position_ + count > cfg_.max_length)
            throw std::runtime_error("Dory2 capacity exhausted");

        std::int32_t write_idx = position_;
        std::int32_t kv_len = position_ + count;
        const bool is_decode = (count == 1);

        ITrtModule& in_mod = is_decode ? *input_decode_ : *input_prefill_;
        ITrtModule& rec_mod = is_decode ? *rec_decode_ : *rec_prefill_;
        ITrtModule& out_mod = is_decode ? *output_decode_ : *output_prefill_;

        // Stage 1: Input block -> input_h_buf_
        {
            TensorMap inputs;
            inputs["token_id"] = Tensor{const_cast<std::int32_t*>(tokens), {count}, DType::kInt32};
            if (input_caches_.has_full_attention()) {
                inputs["cache_write_idx"] = Tensor{&write_idx, {1}, DType::kInt32};
                inputs["kv_len"] = Tensor{&kv_len, {1}, DType::kInt32};
            }
            in_mod.forward_async(inputs);
            input_caches_.advance(in_mod.stream());
            const std::size_t copy_bytes =
                static_cast<std::size_t>(count) * static_cast<std::size_t>(cfg_.hidden_size) * 2U;
            cuda_check(cudaMemcpyAsync(state_buf_[0].data(), input_h_buf_.data(), copy_bytes,
                                       cudaMemcpyDeviceToDevice, in_mod.stream()),
                       "Dory2 initial state copy failed");
        }

        // Stage 2: Shared recurrent block x num_loops (ping-pong state_buf_[0/1])
        handoff_stream(in_mod.stream(), rec_mod.stream());
        std::vector<std::int32_t> loop_cond_rows(static_cast<std::size_t>(num_loops));
        std::vector<std::int32_t> loop_reentries(static_cast<std::size_t>(num_loops));
        int cur_buf = 0;
        const Shape act_shape{count, cfg_.hidden_size};
        for (std::int32_t loop = 0; loop < num_loops; ++loop) {
            const auto lidx = static_cast<std::size_t>(loop);
            loop_cond_rows[lidx] = recurrent_cond_row(num_loops, loop);
            loop_reentries[lidx] = loop > 0 ? 1 : 0;
            const int next_buf = 1 - cur_buf;

            recurrent_caches_[lidx].bind_to(rec_mod);
            rec_mod.bind_external("input_h", input_h_buf_.data(), act_shape);
            rec_mod.bind_external("state", state_buf_[cur_buf].data(), act_shape);
            rec_mod.bind_external("new_state", state_buf_[next_buf].data());

            TensorMap inputs;
            inputs["cond_row"] = Tensor{&loop_cond_rows[lidx], {1}, DType::kInt32};
            inputs["is_reentry"] = Tensor{&loop_reentries[lidx], {1}, DType::kInt32};
            if (recurrent_caches_[lidx].has_full_attention()) {
                inputs["cache_write_idx"] = Tensor{&write_idx, {1}, DType::kInt32};
                inputs["kv_len"] = Tensor{&kv_len, {1}, DType::kInt32};
            }
            rec_mod.forward_async(inputs);
            recurrent_caches_[lidx].advance(rec_mod.stream());
            cur_buf = next_buf;
        }

        // Stage 3: Output block -> logits
        handoff_stream(rec_mod.stream(), out_mod.stream());
        std::int32_t out_cond_row = num_loops - 1;
        out_mod.bind_external("state", state_buf_[cur_buf].data(), act_shape);
        TensorMap out_inputs;
        out_inputs["cond_row"] = Tensor{&out_cond_row, {1}, DType::kInt32};
        if (output_caches_.has_full_attention()) {
            out_inputs["cache_write_idx"] = Tensor{&write_idx, {1}, DType::kInt32};
            out_inputs["kv_len"] = Tensor{&kv_len, {1}, DType::kInt32};
        }

        if (read_logits) {
            const auto outputs = out_mod.forward(out_inputs);
            const auto found = outputs.find("logits");
            if (found == outputs.end() || found->second.data == nullptr ||
                found->second.dtype != kFP32 || found->second.shape != Shape{1, cfg_.vocab})
                throw std::runtime_error("Dory2 output engine did not return its logits");
            std::memcpy(logits.data(), found->second.data, logits.size() * sizeof(float));
            if (std::any_of(logits.begin(), logits.end(),
                            [](float x) { return !std::isfinite(x); }))
                throw std::runtime_error("Dory2 output engine returned non-finite logits");
        } else {
            out_mod.forward_async(out_inputs);
        }
        output_caches_.advance(out_mod.stream());
        cuda_check(cudaStreamSynchronize(out_mod.stream()), "Dory2 chunk sync failed");
        position_ += count;
    }

    TextResult generate(const std::vector<std::int32_t>& prompt, std::int32_t max_new,
                        std::int32_t num_loops, const SamplingParams& sampling) {
        auto sampler = create_sampler(sampling);
        struct StreamDrainGuard {
            Pipeline* self;
            bool completed{false};
            ~StreamDrainGuard() {
                if (!completed)
                    self->sync_all_stages();
            }
        } drain{this};

        const cudaStream_t reset_stream = input_decode_->stream();
        input_caches_.reset(reset_stream);
        for (auto& loop_cache : recurrent_caches_)
            loop_cache.reset(reset_stream);
        output_caches_.reset(reset_stream);
        cuda_check(cudaStreamSynchronize(reset_stream), "Dory2 state reset sync failed");
        position_ = 0;

        for (ITrtModule* mod : {input_prefill_.get(), input_decode_.get(), rec_prefill_.get(),
                                rec_decode_.get(), output_prefill_.get(), output_decode_.get()}) {
            mod->reset_execution_context();
        }

        auto start = std::chrono::steady_clock::now();
        std::vector<float> logits(static_cast<std::size_t>(cfg_.vocab));
        std::size_t offset = 0;
        while (offset < prompt.size()) {
            const auto remaining = prompt.size() - offset;
            const auto chunk = static_cast<std::int32_t>(
                std::min<std::size_t>(remaining, static_cast<std::size_t>(cfg_.max_prefill_chunk)));
            const bool is_last = (offset + static_cast<std::size_t>(chunk) == prompt.size());
            step_chunk(prompt.data() + offset, chunk, num_loops, logits, is_last);
            offset += static_cast<std::size_t>(chunk);
        }
        const auto prefill_ms = milliseconds(start);

        start = std::chrono::steady_clock::now();
        std::vector<std::int32_t> generated;
        for (std::int32_t i = 0; i < max_new; ++i) {
            const auto next = sampler->sample(logits.data(), cfg_.vocab, sampling);
            generated.push_back(next.token_id);
            if (next.is_eos || i + 1 == max_new)
                break;
            step_chunk(&next.token_id, 1, num_loops, logits, true);
        }
        output_decode_->sync();
        drain.completed = true;
        return TextResult(tokenizer_->decode(generated), generated, prefill_ms,
                          milliseconds(start));
    }

    Config cfg_;
    StageCaches input_caches_;
    std::vector<StageCaches> recurrent_caches_;
    StageCaches output_caches_;
    DeviceTensor input_h_buf_;
    DeviceTensor state_buf_[2];
    CudaEvent handoff_event_;
    std::int32_t position_{0};

    std::unique_ptr<ITrtModule> input_prefill_;
    std::unique_ptr<ITrtModule> input_decode_;
    std::unique_ptr<ITrtModule> rec_prefill_;
    std::unique_ptr<ITrtModule> rec_decode_;
    std::unique_ptr<ITrtModule> output_prefill_;
    std::unique_ptr<ITrtModule> output_decode_;
    std::unique_ptr<Tokenizer> tokenizer_;
    std::vector<internal::ConfigField> fields_;
    std::atomic<bool> active_{false};
};

} // namespace
} // namespace trtmc::dory2

TRTMC_DECLARE_EXTERNAL_FAMILY("dory2")

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("dory2 does not support --kv-cache-size");
    return new trtmc::dory2::Pipeline(context);
}
