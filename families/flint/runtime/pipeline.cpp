/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/flint/runtime/continuation.h"
#include "families/flint/runtime/diagnostics.h"
#include "families/flint/runtime/sampler.h"
#include "families/flint/runtime/tokenizer.h"
#include "trtmc/internal/config.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <cuda_runtime_api.h>
#include <limits>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <ostream>
#include <stdexcept>
#include <streambuf>
#include <string>
#include <vector>

namespace trtmc::flint {
namespace {
using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

// TensorRT asks for 256-byte aligned tensor addresses. Each position value
// gets its own aligned slot so a layer binds it without a per-step upload.
constexpr std::size_t kPositionStride = 256 / sizeof(std::int32_t);

void check_cuda(cudaError_t status, const char* what) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("Flint ") + what + ": " + cudaGetErrorString(status));
}

int32_t checked_int(const nlohmann::json& value, int32_t minimum) {
    if (!value.is_number_integer() ||
        (value.is_number_unsigned() && value.get<uint64_t>() > INT32_MAX))
        throw std::runtime_error("invalid Flint runtime integer");
    auto n = value.get<int64_t>();
    if (n < minimum || n > INT32_MAX)
        throw std::runtime_error("invalid Flint runtime integer");
    return static_cast<int32_t>(n);
}

void check_cache_bytes(int64_t heads, int64_t rows, int64_t dim) {
    if (heads > std::numeric_limits<std::ptrdiff_t>::max() / 2 / dim / rows)
        throw std::runtime_error("Flint cache byte size exceeds addressable storage");
}

class Stream final {
  public:
    Stream() { check_cuda(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "stream"); }
    ~Stream() { cudaStreamDestroy(stream_); }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
    cudaStream_t get() const { return stream_; }

  private:
    cudaStream_t stream_{nullptr};
};

class PinnedBuffer final {
  public:
    explicit PinnedBuffer(std::size_t bytes) { check_cuda(cudaMallocHost(&data_, bytes), "host"); }
    ~PinnedBuffer() { cudaFreeHost(data_); }
    PinnedBuffer(const PinnedBuffer&) = delete;
    PinnedBuffer& operator=(const PinnedBuffer&) = delete;
    template <typename T>
    T* as() const {
        return static_cast<T*>(data_);
    }

  private:
    void* data_{nullptr};
};

// Engine plans are up to 1.6 GB each. Reading every plan into one reused
// page-locked buffer avoids a fresh allocation per plan and lets TensorRT
// upload the weights from pinned memory.
class PlanBuffer final : public std::streambuf {
  public:
    explicit PlanBuffer(std::size_t capacity) : capacity_(capacity) {
        if (cudaMallocHost(reinterpret_cast<void**>(&pinned_), capacity) != cudaSuccess) {
            (void)cudaGetLastError();
            pinned_ = nullptr;
            pageable_.resize(capacity);
        }
    }
    ~PlanBuffer() override {
        if (pinned_ != nullptr)
            cudaFreeHost(pinned_);
    }
    PlanBuffer(const PlanBuffer&) = delete;
    PlanBuffer& operator=(const PlanBuffer&) = delete;

    std::size_t read(const BundleReader& reader, const std::string& name) {
        size_ = 0;
        std::ostream output(this);
        reader.copy_section(name, output);
        if (size_ != reader.find_section(name)->length)
            throw std::runtime_error("cannot read Flint engine " + name);
        return size_;
    }
    const char* data() const { return pinned_ != nullptr ? pinned_ : pageable_.data(); }

  protected:
    std::streamsize xsputn(const char* source, std::streamsize count) override {
        const auto bytes = static_cast<std::size_t>(count);
        if (bytes > capacity_ - size_)
            return 0;
        std::memcpy((pinned_ != nullptr ? pinned_ : pageable_.data()) + size_, source, bytes);
        size_ += bytes;
        return count;
    }
    int_type overflow(int_type value) override {
        if (traits_type::eq_int_type(value, traits_type::eof()))
            return traits_type::not_eof(value);
        const char byte = traits_type::to_char_type(value);
        return xsputn(&byte, 1) == 1 ? value : traits_type::eof();
    }

  private:
    std::size_t capacity_{0}, size_{0};
    char* pinned_{nullptr};
    std::vector<char> pageable_;
};

DeviceTensor device_tensor(std::vector<int64_t> shape, DType dtype, cudaStream_t stream) {
    DeviceTensor tensor(std::move(shape), dtype, stream);
    if (!tensor.ok())
        throw std::runtime_error("Flint cannot allocate device state");
    return tensor;
}

// One layer's K/V history on the device. The engine reads past_k[heads, n, dim]
// and writes present_k[heads, n + 1, dim], so two buffers alternate roles.
struct Cache {
    std::array<DeviceTensor, 2> k, v;
    int past{0};
    std::int64_t length{1};
    bool dummy{true};
};

// Device memory owned by the modules that bind it (one layer's expert stacks).
class DeviceBuffer final {
  public:
    explicit DeviceBuffer(std::size_t bytes) {
        check_cuda(cudaMalloc(&data_, bytes), "expert allocation");
    }
    ~DeviceBuffer() { cudaFree(data_); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    char* data() const { return static_cast<char*>(data_); }

  private:
    void* data_{nullptr};
};

// Expert stack inputs of a layer engine, in the order of experts/<layer>.bin.
constexpr std::array<const char*, 3> kExpertInputs{"experts_gate", "experts_up", "experts_down"};

class Pipeline final : public ITextGeneration, public internal::IModel, public Diagnostics {
  public:
    explicit Pipeline(const FamilyContext& context) : primary_(context.reader.info().task) {
        const auto raw = context.reader.read_section("runtime.json");
        config_ = nlohmann::json::parse(raw.begin(), raw.end());
        hidden_ = checked_int(config_.at("hidden_size"), 1);
        heads_ = checked_int(config_.at("num_key_value_heads"), 1);
        dim_ = checked_int(config_.at("head_dim"), 1);
        vocab_ = checked_int(config_.at("vocab_size"), 1);
        limit_ = checked_int(config_.at("max_sequence_length"), 1);
        const auto layer_count = checked_int(config_.at("num_hidden_layers"), 1);
        types_ = config_.at("layer_types").get<std::vector<std::string>>();
        if (limit_ > INT32_MAX - 2 ||
            limit_ > checked_int(config_.at("max_position_embeddings"), 1) ||
            types_.size() != static_cast<std::size_t>(layer_count))
            throw std::runtime_error("invalid Flint runtime dimensions");
        check_cache_bytes(heads_, static_cast<int64_t>(limit_) + 1, dim_);
        for (const auto& type : types_) {
            if (type == "sliding_attention")
                window_ = checked_int(config_.at("sliding_window"), 2);
            else if (type != "full_attention")
                throw std::runtime_error("invalid Flint attention type");
        }
        const auto& stops = config_.at("eos_token_id");
        if (!stops.is_array() || stops.empty())
            throw std::runtime_error("invalid Flint end tokens");
        for (const auto& value : stops) {
            auto token = checked_int(value, 0);
            if (token >= vocab_)
                throw std::runtime_error("invalid Flint end token");
            eos_.push_back(token);
        }
        const auto* embedding = context.reader.find_section("embedding.bf16");
        if (!embedding || embedding->length != static_cast<std::size_t>(hidden_) * vocab_ * 2)
            throw std::runtime_error("invalid Flint embedding section");
        embedding_ = context.reader.read_section("embedding.bf16");
        const auto tokenizer = context.reader.read_section("tokenizer.json");
        tokenizer_ = CreateBpeTokenizer(tokenizer.data(), tokenizer.size(), false, vocab_);
        // All engines share one stream, so a step is a single in-order chain.
        stream_ = std::make_shared<Stream>();
        ModuleCreateOptions options{};
        options.stream = stream_->get();
        // Bundles with prefill_max_length hold decode/<layer>.plan,
        // prefill/<layer>.plan and experts/<layer>.bin; older bundles hold
        // layers/<layer>.plan with constant experts and run prompts one token
        // at a time.
        const bool split = config_.contains("prefill_max_length");
        if (split) {
            prefill_rows_ = checked_int(config_.at("prefill_max_length"), 0);
            if (prefill_rows_ == 1 || prefill_rows_ > limit_)
                throw std::runtime_error("invalid Flint prefill_max_length");
            check_cache_bytes(heads_, static_cast<int64_t>(limit_) + 1 + prefill_rows_, dim_);
        }
        const auto dense = config_.at("mlp_only_layers").get<std::vector<std::int32_t>>();
        const auto layer_plan = [&](const char* kind, std::size_t i) {
            return std::string(kind) + "/" + std::to_string(i) + ".plan";
        };
        std::vector<std::string> sections{"head.plan"};
        std::vector<bool> routed(types_.size(), false);
        for (std::size_t i = 0; i < types_.size(); ++i) {
            sections.push_back(layer_plan(split ? "decode" : "layers", i));
            if (prefill_rows_ > 0)
                sections.push_back(layer_plan("prefill", i));
            routed[i] = split && std::find(dense.begin(), dense.end(),
                                           static_cast<std::int32_t>(i)) == dense.end();
            if (routed[i])
                sections.push_back("experts/" + std::to_string(i) + ".bin");
        }
        std::size_t largest = 0;
        for (const auto& name : sections) {
            const auto* section = context.reader.find_section(name);
            if (section == nullptr)
                throw std::runtime_error("missing Flint bundle section " + name);
            largest = std::max<std::size_t>(largest, section->length);
        }
        PlanBuffer buffer(largest);
        auto load = [&](const std::string& name, const std::vector<ModuleExternalBinding>& experts,
                        const std::shared_ptr<DeviceBuffer>& owner) {
            const auto size = buffer.read(context.reader, name);
            auto module =
                experts.empty()
                    ? context.backend.create_module(buffer.data(), size, options)
                    : context.backend.create_module_prebound(buffer.data(), size, options, experts);
            if (!module || !module->ok())
                throw std::runtime_error("cannot load Flint engine " + name);
            check_expert_inputs(*module, experts, name);
            module->keep_alive(stream_);
            if (owner)
                module->keep_alive(owner);
            return module;
        };
        for (std::size_t i = 0; i < types_.size(); ++i) {
            std::vector<ModuleExternalBinding> experts;
            std::shared_ptr<DeviceBuffer> owner;
            if (routed[i]) {
                // One device copy of the gate, up and down stacks (equal sizes,
                // back to back), bound by the decode and prefill engines.
                const auto name = "experts/" + std::to_string(i) + ".bin";
                const auto size = buffer.read(context.reader, name);
                if (size == 0 || size % kExpertInputs.size() != 0)
                    throw std::runtime_error("invalid Flint expert section " + name);
                owner = std::make_shared<DeviceBuffer>(size);
                check_cuda(cudaMemcpy(owner->data(), buffer.data(), size, cudaMemcpyHostToDevice),
                           "expert upload");
                const auto bytes = size / kExpertInputs.size();
                for (std::size_t j = 0; j < kExpertInputs.size(); ++j)
                    experts.push_back({kExpertInputs[j], owner->data() + j * bytes, bytes});
            }
            layers_.push_back(load(layer_plan(split ? "decode" : "layers", i), experts, owner));
            if (prefill_rows_ > 0)
                prefills_.push_back(load(layer_plan("prefill", i), experts, owner));
        }
        head_ = load("head.plan", {}, nullptr);
        validate_engines();
        allocate_device_state();
        continuation_ = std::make_unique<Continuation>(
            *tokenizer_, vocab_, limit_,
            [this](const auto& ids, const auto& config) { return generate_tokens(ids, config); });
    }

    ~Pipeline() override { cudaStreamSynchronize(stream_->get()); }

    const char* task() const noexcept override { return primary_.c_str(); }
    std::vector<internal::TaskInstance> task_bindings() override {
        return {continuation_->binding()};
    }
    std::int32_t default_max_new_tokens() const override { return 128; }

    LogitTrace trace_logits(const std::string& prompt, std::int32_t steps) override {
        const std::lock_guard<std::mutex> guard(mutex_);
        LogitTrace trace;
        trace.prompt_ids = tokenizer_->encode(prompt);
        if (steps < 1 || trace.prompt_ids.empty() ||
            trace.prompt_ids.size() + static_cast<std::size_t>(steps) >
                static_cast<std::size_t>(limit_))
            throw std::invalid_argument("invalid Flint logit trace request");
        reset();
        auto logits = prefill(trace.prompt_ids);
        for (int i = 0; i < steps; ++i) {
            trace.rows.push_back(logits);
            auto token = static_cast<std::int32_t>(std::max_element(logits.begin(), logits.end()) -
                                                   logits.begin());
            trace.generated_ids.push_back(token);
            if (std::find(eos_.begin(), eos_.end(), token) != eos_.end())
                break;
            if (i + 1 < steps)
                logits = step(token, true);
        }
        return trace;
    }

    TextResult generate(const std::string& prompt, const TextGenerationConfig& cfg) override {
        return continuation_->generate(prompt, cfg);
    }

  private:
    TextResult generate_tokens(const std::vector<std::int32_t>& ids,
                               const TextGenerationConfig& cfg) {
        const std::lock_guard<std::mutex> guard(mutex_);
        reset();
        TextResult result;
        if (cfg.max_new_tokens == 0)
            return result;
        auto params = flint_sampling_params_from_config(cfg, eos_.front());
        auto sampler = create_flint_sampler(params);
        const auto start = Clock::now();
        auto logits = prefill(ids);
        result.prefill_ms = elapsed(start);
        const auto decode_start = Clock::now();
        for (int i = 0; i < cfg.max_new_tokens; ++i) {
            const auto selected = sampler->sample(logits.data(), vocab_, params).token_id;
            result.token_ids.push_back(selected);
            const bool stop = cfg.eos_token_id >= 0
                                  ? selected == cfg.eos_token_id
                                  : std::find(eos_.begin(), eos_.end(), selected) != eos_.end();
            if (stop || i + 1 == cfg.max_new_tokens)
                break;
            logits = step(selected, true);
        }
        result.decode_ms = elapsed(decode_start);
        result.text = tokenizer_->decode(result.token_ids);
        return result;
    }

    static void require(const ITrtModule& module, const std::string& name, DType dtype,
                        bool input) {
        if ((input ? !module.has_input(name) : !module.has_output(name)) ||
            module.tensor_dtype(name) != dtype)
            throw std::runtime_error("Flint engine has an invalid tensor '" + name + "'");
    }

    static void bind(ITrtModule& module, const std::string& name, void* data,
                     const std::vector<int64_t>& shape = {}) {
        module.bind_external(name, data, shape);
        if (module.device_ptr(name) != data)
            throw std::runtime_error("Flint engine did not bind tensor '" + name + "'");
    }

    // Every expert stack input of an engine must be bound to the bundle's
    // section at its exact size; an unbound stack would read garbage.
    static void check_expert_inputs(const ITrtModule& module,
                                    const std::vector<ModuleExternalBinding>& experts,
                                    const std::string& name) {
        std::size_t inputs = 0;
        for (const auto& info : module.input_info())
            inputs += info.name.rfind("experts_", 0) == 0 ? 1 : 0;
        if (inputs != experts.size())
            throw std::runtime_error("Flint engine " + name +
                                     " expert inputs do not match the bundle");
        for (const auto& binding : experts) {
            std::size_t bytes = dtype_size(module.tensor_dtype(binding.tensor_name));
            for (const auto extent : module.tensor_shape(binding.tensor_name))
                bytes *= static_cast<std::size_t>(extent);
            if (module.tensor_dtype(binding.tensor_name) != DType::kBFloat16 ||
                bytes != binding.capacity_bytes)
                throw std::runtime_error("Flint expert section size differs from engine " + name);
        }
    }

    static void require_layer(const ITrtModule& module) {
        require(module, "hidden", DType::kBFloat16, true);
        require(module, "hidden_out", DType::kBFloat16, false);
        require(module, "mask", DType::kFloat32, true);
        for (const auto* name : {"past_k", "past_v"})
            require(module, name, DType::kBFloat16, true);
        for (const auto* name : {"present_k", "present_v"})
            require(module, name, DType::kBFloat16, false);
    }

    void validate_layer(const ITrtModule& module, std::int64_t capacity, bool sliding) const {
        const std::vector<int64_t> hidden{1, hidden_};
        if (module.tensor_shape("hidden") != hidden || module.tensor_shape("hidden_out") != hidden)
            throw std::runtime_error("invalid Flint layer hidden shape");
        if (sliding || module.has_input("position")) {
            require(module, "position", DType::kInt32, true);
            if (module.tensor_shape("position") != std::vector<int64_t>{1})
                throw std::runtime_error("invalid Flint position shape");
        }
        for (auto selector : {ProfileShapeSelector::kMin, ProfileShapeSelector::kMax}) {
            const auto n = selector == ProfileShapeSelector::kMin ? int64_t{1} : capacity;
            const std::vector<int64_t> cache{heads_, n, dim_};
            for (const auto* name : {"past_k", "past_v"})
                if (module.input_profile_shape(name, 0, selector) != cache)
                    throw std::runtime_error("invalid Flint layer cache profile");
            if (module.input_profile_shape("mask", 0, selector) !=
                std::vector<int64_t>{1, 1, n + 1})
                throw std::runtime_error("invalid Flint layer mask profile");
        }
        for (const auto* name : {"present_k", "present_v"})
            if (module.tensor_shape(name) != std::vector<int64_t>{heads_, capacity + 1, dim_})
                throw std::runtime_error("invalid Flint layer cache output shape");
    }

    void validate_engines() {
        capacities_.resize(layers_.size());
        for (std::size_t i = 0; i < layers_.size(); ++i) {
            auto& module = *layers_[i];
            require_layer(module);
            const auto max = module.input_profile_shape("past_k", 0, ProfileShapeSelector::kMax);
            if (max.size() != 3 || max[0] != heads_ || max[2] != dim_ || max[1] < 1 ||
                max[1] != (types_[i] == "sliding_attention" ? std::min(limit_, window_) : limit_))
                throw std::runtime_error("Flint engine has an invalid KV cache profile");
            validate_layer(module, max[1], types_[i] == "sliding_attention");
            capacities_[i] = max[1];
        }
        require(*head_, "hidden", DType::kBFloat16, true);
        require(*head_, "logits", DType::kFloat32, false);
        if (head_->tensor_shape("hidden") != std::vector<int64_t>{1, hidden_} ||
            head_->tensor_shape("logits") != std::vector<int64_t>{1, vocab_})
            throw std::runtime_error("Flint head engine has an invalid logits shape");
    }

    // Device buffers are sized once from the engines' maximum cache length and
    // stay bound across requests. Only the KV ping-pong addresses change.
    void allocate_device_state() {
        const auto stream = stream_->get();
        const auto layers = layers_.size();
        for (std::size_t i = 0; i < 2; ++i)
            hiddens_[i] = device_tensor({1, hidden_}, DType::kBFloat16, stream);
        std::vector<std::int32_t> positions(static_cast<std::size_t>(limit_) * kPositionStride);
        for (std::int32_t p = 0; p < limit_; ++p)
            positions[static_cast<std::size_t>(p) * kPositionStride] = p;
        positions_ = device_tensor({static_cast<int64_t>(positions.size())}, DType::kInt32, stream);
        std::vector<float> mask(static_cast<std::size_t>(limit_) + 2, 0.0F);
        zero_mask_ = device_tensor({static_cast<int64_t>(mask.size())}, DType::kFloat32, stream);
        check_cuda(cudaMemcpyAsync(zero_mask_.data(), mask.data(), mask.size() * sizeof(float),
                                   cudaMemcpyHostToDevice, stream),
                   "mask upload");
        mask.front() = -1e30F;
        dummy_mask_ = device_tensor({static_cast<int64_t>(mask.size())}, DType::kFloat32, stream);
        check_cuda(cudaMemcpyAsync(dummy_mask_.data(), mask.data(), mask.size() * sizeof(float),
                                   cudaMemcpyHostToDevice, stream),
                   "mask upload");
        check_cuda(cudaMemcpyAsync(positions_.data(), positions.data(),
                                   positions.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice,
                                   stream),
                   "position upload");
        caches_.resize(layers);
        prefill_capacities_.resize(layers);
        rows_.resize(layers);
        if (prefill_rows_ > 0) {
            for (std::size_t i = 0; i < 2; ++i)
                prefill_hiddens_[i] =
                    device_tensor({prefill_rows_, hidden_}, DType::kBFloat16, stream);
            prefill_positions_ = device_tensor({prefill_rows_}, DType::kInt32, stream);
            host_positions_ = std::make_unique<PinnedBuffer>(static_cast<std::size_t>(limit_) * 4);
            for (std::int32_t p = 0; p < limit_; ++p)
                host_positions_->as<std::int32_t>()[p] = p;
            // A prefill mask is [rows, cache rows + rows]; the cache holds at
            // most limit_ + 1 rows (the dummy slot) before the chunk.
            mask_stride_ = static_cast<std::size_t>(prefill_rows_) * (limit_ + 1 + prefill_rows_);
            for (auto& mask : prefill_masks_)
                mask = device_tensor({static_cast<int64_t>(mask_stride_)}, DType::kFloat32, stream);
            host_masks_ = std::make_unique<PinnedBuffer>(2 * mask_stride_ * sizeof(float));
        }
        for (std::size_t i = 0; i < layers; ++i) {
            auto& module = *layers_[i];
            // A prefill call appends up to prefill_rows_ rows to the cache.
            rows_[i] = capacities_[i] + 1 + prefill_rows_;
            for (auto* pair : {&caches_[i].k, &caches_[i].v})
                for (auto& buffer : *pair)
                    buffer = device_tensor({heads_, rows_[i], dim_}, DType::kBFloat16, stream);
            bind(module, "hidden", hiddens_[i % 2].data());
            bind(module, "hidden_out", hiddens_[(i + 1) % 2].data());
            if (prefill_rows_ == 0)
                continue;
            auto& prefill = *prefills_[i];
            require_layer(prefill);
            const auto past = prefill.input_profile_shape("past_k", 0, ProfileShapeSelector::kMax);
            const auto rows = prefill.input_profile_shape("hidden", 0, ProfileShapeSelector::kMax);
            const auto min = prefill.input_profile_shape("hidden", 0, ProfileShapeSelector::kMin);
            if (past.size() != 3 || past[0] != heads_ || past[2] != dim_ || past[1] < 1 ||
                past[1] > limit_ || rows.size() != 2 || rows[0] < prefill_rows_ ||
                rows[1] != hidden_ || min.empty() || min[0] > 2)
                throw std::runtime_error("Flint prefill engine has an invalid profile");
            prefill_capacities_[i] = past[1];
            bind(prefill, "hidden", prefill_hiddens_[i % 2].data());
            bind(prefill, "hidden_out", prefill_hiddens_[(i + 1) % 2].data());
        }
        logits_ = device_tensor({1, vocab_}, DType::kFloat32, stream);
        bind(*head_, "hidden", hiddens_[layers % 2].data());
        bind(*head_, "logits", logits_.data());
        host_logits_ = std::make_unique<PinnedBuffer>(static_cast<std::size_t>(vocab_) * 4);
        // Embedding rows are staged per position, so queued uploads never share
        // a host slot that a later step overwrites.
        host_tokens_ =
            std::make_unique<PinnedBuffer>(static_cast<std::size_t>(limit_) * hidden_ * 2);
        check_cuda(cudaStreamSynchronize(stream), "device state setup");
    }

    void reset() {
        const auto stream = stream_->get();
        // A failed request may leave uploads queued from the staging rows.
        check_cuda(cudaStreamSynchronize(stream), "request reset");
        position_ = 0;
        const auto bytes = static_cast<std::size_t>(heads_) * dim_ * 2;
        for (auto& cache : caches_) {
            cache.past = 0;
            cache.length = 1;
            cache.dummy = true;
            // The masked dummy row must be finite: NaN * 0 would still poison
            // the attention output.
            check_cuda(cudaMemsetAsync(cache.k[0].data(), 0, bytes, stream), "cache reset");
            check_cuda(cudaMemsetAsync(cache.v[0].data(), 0, bytes, stream), "cache reset");
        }
    }

    // Prompt rows run through the prefill engines in chunks of up to
    // prefill_rows_ rows. No chunk has one row; a lone row (a one-token prompt)
    // runs through the decode engine.
    std::vector<float> prefill(const std::vector<std::int32_t>& ids) {
        const auto count = static_cast<std::int64_t>(ids.size());
        std::int64_t start = 0;
        if (prefill_rows_ > 0) {
            while (count - start >= 2) {
                auto rows = std::min<std::int64_t>(prefill_rows_, count - start);
                if (count - start - rows == 1)
                    --rows;
                if (rows < 2)
                    break;
                run_chunk(ids, start, rows);
                start += rows;
            }
            if (start == count) {
                // The head reads the last prompt row.
                const auto bytes = static_cast<std::size_t>(hidden_) * 2;
                const auto* last =
                    static_cast<const char*>(prefill_hiddens_[layers_.size() % 2].data()) +
                    static_cast<std::size_t>(chunk_rows_ - 1) * bytes;
                check_cuda(cudaMemcpyAsync(hiddens_[layers_.size() % 2].data(), last, bytes,
                                           cudaMemcpyDeviceToDevice, stream_->get()),
                           "prefill row copy");
                return run_head();
            }
        }
        for (auto i = start; i + 1 < count; ++i)
            step(ids[static_cast<std::size_t>(i)], false);
        return step(ids.back(), true);
    }

    // mask[row][column] for one attention kind: column c holds position
    // c - length + start (column 0 is the masked dummy slot while it remains).
    void write_mask(float* mask, const Cache& cache, std::int64_t rows, bool sliding) const {
        const auto columns = cache.length + rows;
        for (std::int64_t t = 0; t < rows; ++t)
            for (std::int64_t c = 0; c < columns; ++c) {
                const auto distance = cache.length + t - c;
                const bool visible =
                    distance >= 0 && (!sliding || distance < window_) && !(cache.dummy && c == 0);
                mask[t * columns + c] = visible ? 0.0F : -1e30F;
            }
    }

    void run_chunk(const std::vector<std::int32_t>& ids, std::int64_t start, std::int64_t rows) {
        if (start != position_ || start + rows > limit_)
            throw std::out_of_range("Flint prompt chunk outside model capacity");
        const auto stream = stream_->get();
        // The host masks of the previous chunk must be uploaded before reuse.
        check_cuda(cudaStreamSynchronize(stream), "prefill chunk");
        const auto bytes = static_cast<std::size_t>(hidden_) * 2;
        auto* staged = host_tokens_->as<char>() + static_cast<std::size_t>(start) * bytes;
        for (std::int64_t t = 0; t < rows; ++t) {
            const auto token = ids[static_cast<std::size_t>(start + t)];
            if (token < 0 || token >= vocab_)
                throw std::out_of_range("Flint token outside the vocabulary");
            std::memcpy(staged + t * bytes,
                        embedding_.data() + static_cast<std::size_t>(token) * bytes, bytes);
        }
        check_cuda(cudaMemcpyAsync(prefill_hiddens_[0].data(), staged,
                                   static_cast<std::size_t>(rows) * bytes, cudaMemcpyHostToDevice,
                                   stream),
                   "embedding upload");
        check_cuda(
            cudaMemcpyAsync(prefill_positions_.data(), host_positions_->as<std::int32_t>() + start,
                            static_cast<std::size_t>(rows) * 4, cudaMemcpyHostToDevice, stream),
            "position upload");
        // Every layer of one attention kind has the same cache state.
        std::array<std::int64_t, 2> owner{-1, -1};
        for (std::size_t i = 0; i < layers_.size(); ++i) {
            const int kind = types_[i] == "sliding_attention" ? 1 : 0;
            if (owner[kind] >= 0) {
                const auto& first = caches_[static_cast<std::size_t>(owner[kind])];
                if (first.length != caches_[i].length || first.dummy != caches_[i].dummy)
                    throw std::logic_error("Flint layer caches diverged");
                continue;
            }
            owner[kind] = static_cast<std::int64_t>(i);
            const auto columns = caches_[i].length + rows;
            if (static_cast<std::size_t>(rows * columns) > mask_stride_)
                throw std::out_of_range("Flint prefill mask exceeds its buffer");
            auto* host = host_masks_->as<float>() + kind * mask_stride_;
            write_mask(host, caches_[i], rows, kind == 1);
            check_cuda(cudaMemcpyAsync(prefill_masks_[kind].data(), host,
                                       static_cast<std::size_t>(rows * columns) * sizeof(float),
                                       cudaMemcpyHostToDevice, stream),
                       "mask upload");
        }
        for (std::size_t i = 0; i < layers_.size(); ++i) {
            auto& module = *prefills_[i];
            auto& cache = caches_[i];
            if (cache.length > prefill_capacities_[i] || cache.length + rows > rows_[i])
                throw std::out_of_range("Flint cache exceeds the prefill engine profile");
            const auto next = 1 - cache.past;
            const std::vector<int64_t> shape{heads_, cache.length, dim_};
            bind(module, "hidden", prefill_hiddens_[i % 2].data(), {rows, hidden_});
            bind(module, "past_k", cache.k[cache.past].data(), shape);
            bind(module, "past_v", cache.v[cache.past].data(), shape);
            bind(module, "present_k", cache.k[next].data());
            bind(module, "present_v", cache.v[next].data());
            bind(module, "mask", prefill_masks_[types_[i] == "sliding_attention" ? 1 : 0].data(),
                 {1, rows, cache.length + rows});
            if (module.has_input("position"))
                bind(module, "position", prefill_positions_.data(), {rows});
            module.forward_device_async({});
            advance(i, rows);
        }
        chunk_rows_ = rows;
        position_ += static_cast<std::int32_t>(rows);
    }

    void run_layer(std::size_t i) {
        auto& module = *layers_[i];
        auto& cache = caches_[i];
        const auto past = cache.past;
        const auto next = 1 - past;
        if (cache.length > capacities_[i])
            throw std::out_of_range("Flint cache exceeds the engine profile");
        const std::vector<int64_t> shape{heads_, cache.length, dim_};
        bind(module, "past_k", cache.k[past].data(), shape);
        bind(module, "past_v", cache.v[past].data(), shape);
        bind(module, "present_k", cache.k[next].data());
        bind(module, "present_v", cache.v[next].data());
        bind(module, "mask", (cache.dummy ? dummy_mask_ : zero_mask_).data(),
             {1, 1, cache.length + 1});
        if (module.has_input("position"))
            bind(module, "position",
                 static_cast<std::int32_t*>(positions_.data()) + position_ * kPositionStride);
        module.forward_device_async({});
        advance(i, 1);
    }

    // After an engine call appended `rows` rows to present_k/v.
    void advance(std::size_t i, std::int64_t rows) {
        auto& cache = caches_[i];
        const auto past = cache.past;
        const auto next = 1 - past;
        const auto length = cache.length + rows;
        // Keep the last window-1 real tokens for the next sliding step.
        const std::int64_t keep =
            types_[i] == "sliding_attention" ? std::min<std::int64_t>(length, window_ - 1) : length;
        if (keep == length) {
            cache.past = next;
        } else {
            // Move the newest rows of each head to the front of the past buffer.
            const auto row = static_cast<std::size_t>(dim_) * 2;
            const auto kept = static_cast<std::size_t>(keep) * row;
            const auto total = static_cast<std::size_t>(length) * row;
            for (auto* pair : {&cache.k, &cache.v}) {
                const auto* newest = static_cast<const char*>((*pair)[next].data()) + total - kept;
                check_cuda(cudaMemcpy2DAsync((*pair)[past].data(), kept, newest, total, kept,
                                             static_cast<std::size_t>(heads_),
                                             cudaMemcpyDeviceToDevice, stream_->get()),
                           "sliding cache copy");
            }
        }
        cache.dummy = cache.dummy && keep == length;
        cache.length = keep;
    }

    // One token through every layer on the device. Only the head output leaves
    // the GPU, and only when the caller needs logits.
    std::vector<float> step(std::int32_t token, bool logits) {
        if (token < 0 || token >= vocab_ || position_ >= limit_)
            throw std::out_of_range("Flint token or position outside model capacity");
        const auto stream = stream_->get();
        const auto bytes = static_cast<std::size_t>(hidden_) * 2;
        auto* row = host_tokens_->as<char>() + static_cast<std::size_t>(position_) * bytes;
        std::memcpy(row, embedding_.data() + static_cast<std::size_t>(token) * bytes, bytes);
        check_cuda(cudaMemcpyAsync(hiddens_[0].data(), row, bytes, cudaMemcpyHostToDevice, stream),
                   "embedding upload");
        for (std::size_t i = 0; i < layers_.size(); ++i)
            run_layer(i);
        ++position_;
        if (!logits)
            return {};
        return run_head();
    }

    std::vector<float> run_head() {
        const auto stream = stream_->get();
        head_->forward_device_async({});
        auto* host = host_logits_->as<float>();
        check_cuda(cudaMemcpyAsync(host, logits_.data(), static_cast<std::size_t>(vocab_) * 4,
                                   cudaMemcpyDeviceToHost, stream),
                   "logits download");
        check_cuda(cudaStreamSynchronize(stream), "step");
        return {host, host + vocab_};
    }

    std::string primary_;
    std::mutex mutex_;
    nlohmann::json config_;
    std::int32_t hidden_, heads_, dim_, vocab_, limit_, window_{0}, position_{0};
    std::int32_t prefill_rows_{0};
    std::int64_t chunk_rows_{0};
    std::size_t mask_stride_{0};
    std::vector<std::int32_t> eos_;
    std::vector<std::string> types_;
    std::vector<char> embedding_;
    std::unique_ptr<ITokenizer> tokenizer_;
    std::shared_ptr<Stream> stream_;
    std::vector<std::unique_ptr<ITrtModule>> layers_, prefills_;
    std::unique_ptr<ITrtModule> head_;
    std::array<DeviceTensor, 2> hiddens_, prefill_hiddens_, prefill_masks_;
    DeviceTensor positions_, zero_mask_, dummy_mask_, logits_, prefill_positions_;
    std::vector<Cache> caches_;
    // Decode and prefill past-length limits, and the cache buffer rows.
    std::vector<std::int64_t> capacities_, prefill_capacities_, rows_;
    std::unique_ptr<PinnedBuffer> host_logits_, host_tokens_, host_positions_, host_masks_;
    std::unique_ptr<Continuation> continuation_;
};
} // namespace

ITask* create_pipeline(const FamilyContext& context) {
    return new Pipeline(context);
}
} // namespace trtmc::flint
