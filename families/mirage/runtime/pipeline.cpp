/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/mirage/runtime/pipeline.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cuda_runtime_api.h>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>

namespace trtmc::mirage {
namespace {

using Clock = std::chrono::steady_clock;

std::int64_t checked_product(std::initializer_list<std::int64_t> dims, const char* what) {
    constexpr std::int64_t kMaxElements = 1LL << 30; // 4 GiB in FP32
    std::int64_t total = 1;
    for (const std::int64_t d : dims) {
        if (d <= 0 || total > kMaxElements / d)
            throw std::runtime_error(std::string("mirage buffer geometry overflow for ") + what);
        total *= d;
    }
    return total;
}

double milliseconds(Clock::time_point from, Clock::time_point to) {
    return std::chrono::duration<double, std::milli>(to - from).count();
}

const internal::ConfigField kConfigFields[] = {
    {"max_new_tokens", internal::ConfigKind::I64, std::nullopt,
     "Most tokens to generate, the end token included. Default: until the end token or the "
     "remaining decode capacity."},
};

void check_cuda(cudaError_t status, const char* what) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("mirage ") + what + ": " + cudaGetErrorString(status));
}

class ScopedCudaDevice {
  public:
    explicit ScopedCudaDevice(int target_device) {
        if (target_device < 0)
            return;
        int previous = -1;
        check_cuda(cudaGetDevice(&previous), "querying caller CUDA device");
        if (previous != target_device) {
            check_cuda(cudaSetDevice(target_device), "selecting engine CUDA device");
            previous_device_ = previous;
            switched_ = true;
        }
    }

    ~ScopedCudaDevice() noexcept {
        if (switched_)
            (void)cudaSetDevice(previous_device_);
    }

    ScopedCudaDevice(const ScopedCudaDevice&) = delete;
    ScopedCudaDevice& operator=(const ScopedCudaDevice&) = delete;

  private:
    int previous_device_{-1};
    bool switched_{false};
};

DeviceTensor device_zeros(std::vector<int64_t> shape, DType dtype) {
    auto tensor = DeviceTensor::zeros(std::move(shape), dtype, nullptr);
    if (!tensor.ok())
        throw std::runtime_error("mirage could not allocate its decode buffers");
    return tensor;
}

std::string normalize_language_prompt(std::string_view raw) {
    std::size_t start = 0;
    while (start < raw.size() && std::isspace(static_cast<unsigned char>(raw[start])))
        ++start;
    std::size_t end = raw.size();
    while (end > start && std::isspace(static_cast<unsigned char>(raw[end - 1])))
        --end;
    if (start == end)
        return "en";

    std::string text;
    text.reserve(end - start);
    for (std::size_t i = start; i < end; ++i)
        text.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(raw[i]))));

    for (const char* prefix : {"lang:", "language:"}) {
        const std::string_view pv(prefix);
        if (text.size() >= pv.size() && text.compare(0, pv.size(), pv) == 0) {
            std::size_t pos = pv.size();
            while (pos < text.size() && std::isspace(static_cast<unsigned char>(text[pos])))
                ++pos;
            return text.substr(pos);
        }
    }
    return text;
}

const float* require_f32_output(const TensorMap& outputs, const char* name, std::size_t expected) {
    const auto found = outputs.find(name);
    if (found == outputs.end() || found->second.data == nullptr ||
        found->second.dtype != DType::kFloat32 || found->second.numel() != expected)
        throw std::runtime_error(std::string("mirage engine returned unusable ") + name);
    return static_cast<const float*>(found->second.data);
}

} // namespace

void validate_buffer_geometry(const RuntimeConfig& config) {
    const std::int64_t layers = config.dec_layers;
    const std::int64_t q_heads = config.dec_q_heads;
    const std::int64_t kv_heads = config.dec_kv_heads;
    const std::int64_t qk_dim = config.dec_qk_dim;
    const std::int64_t v_dim = config.dec_v_dim;
    const std::int64_t mem_len = config.max_memory_length;
    const std::int64_t cap = config.max_sequence_length;
    const std::int64_t hist_taps = static_cast<std::int64_t>(config.dec_taps) - 1;
    const std::int64_t sites = static_cast<std::int64_t>(config.engram_sites.size());
    const std::int64_t ev_hist =
        checked_product({static_cast<std::int64_t>(config.engram_taps) - 1, config.engram_dilation},
                        "engram history");
    (void)checked_product({layers, q_heads, mem_len, qk_dim}, "cross_key");
    (void)checked_product({layers, q_heads, mem_len, v_dim}, "cross_value");
    (void)checked_product({layers, kv_heads, cap, qk_dim}, "cache_key");
    (void)checked_product({layers, kv_heads, cap, v_dim}, "cache_value");
    (void)checked_product({layers, hist_taps, q_heads, qk_dim}, "prev_q");
    (void)checked_product({layers, hist_taps, kv_heads, qk_dim}, "prev_k");
    (void)checked_product({layers, hist_taps, kv_heads, v_dim}, "prev_v");
    (void)checked_product({sites, ev_hist, config.dim}, "prev_ev");
}

RuntimeBuffers allocate_buffers(const RuntimeConfig& config) {
    validate_buffer_geometry(config);
    const std::int64_t layers = config.dec_layers;
    const std::int64_t q_heads = config.dec_q_heads;
    const std::int64_t kv_heads = config.dec_kv_heads;
    const std::int64_t qk_dim = config.dec_qk_dim;
    const std::int64_t v_dim = config.dec_v_dim;
    const std::int64_t mem_len = config.max_memory_length;
    const std::int64_t cap = config.max_sequence_length;
    const std::int64_t hist_taps = config.dec_taps - 1;
    const std::int64_t sites = static_cast<std::int64_t>(config.engram_sites.size());
    const std::int64_t ev_hist =
        static_cast<std::int64_t>(config.engram_taps - 1) * config.engram_dilation;

    RuntimeBuffers b;
    b.cross_key = device_zeros({layers, q_heads, mem_len, qk_dim}, DType::kFloat32);
    b.cross_value = device_zeros({layers, q_heads, mem_len, v_dim}, DType::kFloat32);
    b.cache_key = device_zeros({layers, kv_heads, cap, qk_dim}, DType::kFloat32);
    b.cache_value = device_zeros({layers, kv_heads, cap, v_dim}, DType::kFloat32);
    b.new_key = device_zeros({layers, kv_heads, 1, qk_dim}, DType::kFloat32);
    b.new_value = device_zeros({layers, kv_heads, 1, v_dim}, DType::kFloat32);
    b.prev_q = device_zeros({layers, hist_taps, q_heads * qk_dim}, DType::kFloat32);
    b.prev_k = device_zeros({layers, hist_taps, kv_heads * qk_dim}, DType::kFloat32);
    b.prev_v = device_zeros({layers, hist_taps, kv_heads * v_dim}, DType::kFloat32);
    b.prev_ev = device_zeros({sites, ev_hist, config.dim}, DType::kFloat32);
    b.next_prev_q = device_zeros({layers, hist_taps, q_heads * qk_dim}, DType::kFloat32);
    b.next_prev_k = device_zeros({layers, hist_taps, kv_heads * qk_dim}, DType::kFloat32);
    b.next_prev_v = device_zeros({layers, hist_taps, kv_heads * v_dim}, DType::kFloat32);
    b.next_prev_ev = device_zeros({sites, ev_hist, config.dim}, DType::kFloat32);
    check_cuda(cudaStreamSynchronize(nullptr), "zero-filling decode buffers");
    return b;
}

ParsedRequest
parse_request(const internal::ImagesTextToTextRequest& request,
              const std::unordered_map<std::string, std::vector<std::int32_t>>& language_prefixes) {
    if (!request.tools.empty())
        throw std::invalid_argument("mirage takes no tools");
    if (request.messages.size() != 1)
        throw std::invalid_argument("mirage reads one user message; other roles are not used");
    const internal::ImageView* image = nullptr;
    std::string combined_text;
    const auto& message = request.messages[0];
    if (message.role != internal::MessageRole::User)
        throw std::invalid_argument("mirage reads one user message; other roles are not used");
    for (const auto& part : message.parts) {
        if (const auto* text = std::get_if<internal::TextPartView>(&part)) {
            if (!text->text.empty()) {
                if (!combined_text.empty())
                    combined_text.push_back(' ');
                combined_text.append(text->text.data(), text->text.size());
            }
        } else if (const auto* view = std::get_if<internal::ImageView>(&part)) {
            if (image != nullptr)
                throw std::invalid_argument("mirage reads exactly one image per request");
            image = view;
        } else {
            throw std::invalid_argument(
                "mirage accepts only an image and an optional language tag");
        }
    }
    if (image == nullptr)
        throw std::invalid_argument("mirage needs one image");
    const std::string lang = normalize_language_prompt(combined_text);
    if (language_prefixes.find(lang) == language_prefixes.end())
        throw std::invalid_argument("mirage prompt must be empty or a supported language code (en, "
                                    "de, fr, es, it, nl, pl); got '" +
                                    combined_text + "'");
    return ParsedRequest{image, lang};
}

Span<const internal::ConfigField> config_fields() noexcept {
    return {kConfigFields, sizeof(kConfigFields) / sizeof(kConfigFields[0])};
}

std::int32_t resolve_max_new_tokens(internal::ConfigView config, std::int32_t max_allowed) {
    if (max_allowed < 1)
        throw std::runtime_error("mirage bundle has no decode capacity left after its prefix");
    const auto requested =
        internal::config_get<std::int64_t>(config, config_fields(), "max_new_tokens");
    if (!requested)
        return max_allowed;
    if (*requested < 1 || *requested > max_allowed)
        throw internal::ConfigError("mirage max_new_tokens must be in [1, " +
                                    std::to_string(max_allowed) + "] for this bundle");
    return static_cast<std::int32_t>(*requested);
}

std::int32_t greedy_allowed_token(const float* logits, const std::vector<std::uint8_t>& allowed) {
    std::int32_t best = -1;
    float best_val = -std::numeric_limits<float>::infinity();
    const auto vocab_size = static_cast<std::int32_t>(allowed.size());
    for (std::int32_t index = 0; index < vocab_size; ++index) {
        if (!std::isfinite(logits[index]))
            throw std::runtime_error("mirage decoder produced a non-finite logit");
        if (allowed[static_cast<std::size_t>(index)] && logits[index] > best_val) {
            best_val = logits[index];
            best = index;
        }
    }
    if (best < 0)
        throw std::runtime_error("mirage allowed vocabulary mask is empty");
    return best;
}

MiragePipeline::MiragePipeline(RuntimeConfig config, std::unique_ptr<RuntimeBuffers> buffers,
                               std::unique_ptr<ITrtModule> encoder,
                               std::unique_ptr<ITrtModule> cross_kv,
                               std::unique_ptr<ITrtModule> decoder, MirageDetokenizer detokenizer,
                               int device_id)
    : config_(std::move(config)), buffers_(std::move(buffers)), encoder_(std::move(encoder)),
      cross_kv_(std::move(cross_kv)), decoder_(std::move(decoder)),
      detokenizer_(std::move(detokenizer)), device_id_(device_id) {
    if (!buffers_ || !encoder_ || !encoder_->ok() || !cross_kv_ || !cross_kv_->ok() || !decoder_ ||
        !decoder_->ok())
        throw std::runtime_error("mirage pipeline needs loaded engines and their buffers");
}

const char* MiragePipeline::task() const noexcept {
    return internal::IImagesTextToText::kTask.data();
}

std::vector<internal::TaskInstance> MiragePipeline::task_bindings() {
    return {internal::bind<internal::IImagesTextToText>(*this, config_fields())};
}

std::int32_t MiragePipeline::decode_step(std::int32_t token, std::int32_t position,
                                         const std::vector<std::int32_t>& history,
                                         const std::vector<std::int32_t>& cross_valid,
                                         const std::vector<std::uint8_t>& allowed) {
    std::int32_t token_value = token;
    std::int32_t pos_value = position;
    auto engram = compute_engram_step(history, config_.engram_sites.size(), config_.engram_orders,
                                      config_.engram_hashes, config_.engram_slots);
    const std::int64_t n_sites = static_cast<std::int64_t>(config_.engram_sites.size());
    const std::int64_t n_tables =
        static_cast<std::int64_t>(config_.engram_orders.size()) * config_.engram_hashes;

    TensorMap inputs;
    inputs["token_id"] = Tensor{&token_value, {1}, DType::kInt32};
    inputs["position"] = Tensor{&pos_value, {1}, DType::kInt32};
    inputs["engram_ids"] = Tensor{engram.ids.data(), {n_sites, n_tables}, DType::kInt32};
    inputs["engram_valid"] = Tensor{engram.valid.data(), {n_sites, n_tables, 1}, DType::kFloat32};
    inputs["cross_valid"] = Tensor{const_cast<std::int32_t*>(cross_valid.data()),
                                   {1, 1, 1, config_.max_memory_length},
                                   DType::kInt32};

    const auto outputs = decoder_->forward(inputs);
    const float* logits =
        require_f32_output(outputs, "logits", static_cast<std::size_t>(config_.vocab_size));

    const auto rows = static_cast<std::size_t>(config_.dec_layers) * config_.dec_kv_heads;
    const auto k_row = static_cast<std::size_t>(config_.dec_qk_dim) * sizeof(float);
    const auto v_row = static_cast<std::size_t>(config_.dec_v_dim) * sizeof(float);
    const auto cap = static_cast<std::size_t>(config_.max_sequence_length);
    const auto pos = static_cast<std::size_t>(position);

    check_cuda(cudaMemcpy2DAsync(static_cast<char*>(buffers_->cache_key.data()) + k_row * pos,
                                 k_row * cap, buffers_->new_key.data(), k_row, k_row, rows,
                                 cudaMemcpyDeviceToDevice, decoder_->stream()),
               "writing key cache");
    check_cuda(cudaMemcpy2DAsync(static_cast<char*>(buffers_->cache_value.data()) + v_row * pos,
                                 v_row * cap, buffers_->new_value.data(), v_row, v_row, rows,
                                 cudaMemcpyDeviceToDevice, decoder_->stream()),
               "writing value cache");

    for (auto [src, dst] : {std::pair{&buffers_->next_prev_q, &buffers_->prev_q},
                            std::pair{&buffers_->next_prev_k, &buffers_->prev_k},
                            std::pair{&buffers_->next_prev_v, &buffers_->prev_v},
                            std::pair{&buffers_->next_prev_ev, &buffers_->prev_ev}}) {
        check_cuda(cudaMemcpyAsync(dst->data(), src->data(), src->nbytes(),
                                   cudaMemcpyDeviceToDevice, decoder_->stream()),
                   "advancing tap history");
    }

    return greedy_allowed_token(logits, allowed);
}

TextResult MiragePipeline::run(const internal::ImagesTextToTextRequest& request,
                               internal::ConfigView config) {
    const auto started = Clock::now();
    const auto parsed = parse_request(request, config_.language_prefixes);
    const auto& prefix = config_.language_prefixes.at(parsed.language);
    const std::int32_t max_allowed =
        config_.max_sequence_length - static_cast<std::int32_t>(prefix.size());
    const std::int32_t max_new_tokens = resolve_max_new_tokens(config, max_allowed);
    auto lb = letterbox_nchw(*parsed.image, config_.canvas);
    const auto preprocessed = Clock::now();

    std::lock_guard<std::mutex> lock(mutex_);
    if (unusable_)
        throw std::runtime_error(
            "mirage pipeline is unusable after a previous CUDA stream synchronization failure");
    ScopedCudaDevice device_guard(device_id_);
    const auto prepared = Clock::now();
    bool gpu_submitted = false;
    bool sync_failed = false;
    try {
        for (auto* buf : {&buffers_->cache_key, &buffers_->cache_value, &buffers_->prev_q,
                          &buffers_->prev_k, &buffers_->prev_v, &buffers_->prev_ev}) {
            gpu_submitted = true;
            check_cuda(cudaMemsetAsync(buf->data(), 0, buf->nbytes(), decoder_->stream()),
                       "clearing decode state");
        }

        // 1. Vision encoder
        std::array<std::int32_t, 2> valid_grid{lb.grid_h, lb.grid_w};
        TensorMap enc_in;
        enc_in["canvas"] =
            Tensor{lb.canvas_nchw.data(), {1, 3, config_.canvas, config_.canvas}, DType::kFloat32};
        enc_in["valid_grid"] = Tensor{valid_grid.data(), {2}, DType::kInt32};
        const auto enc_out = encoder_->forward(enc_in);

        const std::size_t coarse_cells =
            static_cast<std::size_t>(config_.coarse_grid) * config_.coarse_grid;
        const float* enc_mem =
            require_f32_output(enc_out, "encoder_memory", coarse_cells * config_.dim);
        const float* dense_map =
            require_f32_output(enc_out, "dense_map", 64ULL * 64ULL * config_.dense_dim);
        const float* det_map = require_f32_output(enc_out, "det_map", 64ULL * 64ULL * 10ULL);

        // 2. CenterNet proposals + slot feature assembly
        ProposalConfig pcfg;
        pcfg.canvas = config_.canvas;
        pcfg.dim = config_.dim;
        pcfg.dense_dim = config_.dense_dim;
        pcfg.coarse_grid = config_.coarse_grid;
        pcfg.max_objects = config_.max_objects;
        pcfg.max_text_lines = config_.max_text_lines;
        pcfg.vocab_size = config_.vocab_size;
        pcfg.ref_base = config_.ref_base;
        pcfg.lang_tag_start = config_.lang_tag_start;
        pcfg.pad_id = config_.pad_id;
        pcfg.bos_id = config_.bos_id;
        pcfg.unk_id = config_.unk_id;
        pcfg.conf = config_.default_conf;
        pcfg.text_conf = config_.default_text_conf;
        auto memory_plan = build_memory_plan(enc_mem, dense_map, det_map, lb, pcfg);

        // 3. Cross-attention K/V projection (writes directly to prebound cross_key/cross_value)
        const std::int64_t max_slots =
            static_cast<std::int64_t>(config_.max_objects + config_.max_text_lines);
        TensorMap kv_in;
        kv_in["encoder_memory"] = Tensor{const_cast<float*>(enc_mem),
                                         {static_cast<std::int64_t>(coarse_cells), config_.dim},
                                         DType::kFloat32};
        kv_in["slot_features"] = Tensor{
            memory_plan.slot_features.data(), {max_slots, config_.dense_dim + 64}, DType::kFloat32};
        kv_in["slot_pooled"] =
            Tensor{memory_plan.slot_pooled.data(), {max_slots, config_.dim}, DType::kFloat32};
        kv_in["slot_ref_ids"] = Tensor{memory_plan.slot_ref_ids.data(), {max_slots}, DType::kInt32};
        gpu_submitted = true;
        cross_kv_->forward(kv_in);
        if (const cudaError_t err = cudaStreamSynchronize(cross_kv_->stream());
            err != cudaSuccess) {
            sync_failed = true;
            check_cuda(err, "finishing cross-attention K/V projection");
        }

        // 4. Autoregressive prefix + decode
        std::vector<std::int32_t> history;
        history.reserve(static_cast<std::size_t>(config_.max_sequence_length));
        std::int32_t next_token = config_.eos_id;
        std::int32_t position = 0;
        for (const std::int32_t tok : prefix) {
            history.push_back(tok);
            next_token = decode_step(tok, position, history, memory_plan.cross_valid,
                                     memory_plan.allowed_vocab);
            ++position;
        }
        const auto first_token = Clock::now();

        std::vector<std::int32_t> generated;
        generated.reserve(static_cast<std::size_t>(max_new_tokens));
        for (std::int32_t step = 0; step < max_new_tokens; ++step) {
            generated.push_back(next_token);
            if (next_token == config_.eos_id || step + 1 == max_new_tokens)
                break;
            history.push_back(next_token);
            next_token = decode_step(next_token, position, history, memory_plan.cross_valid,
                                     memory_plan.allowed_vocab);
            ++position;
        }
        if (const cudaError_t err = cudaStreamSynchronize(decoder_->stream()); err != cudaSuccess) {
            sync_failed = true;
            check_cuda(err, "finishing decode");
        }
        const auto finished = Clock::now();

        auto text = detokenizer_.decode(generated, config_.ref_base, memory_plan.ref_bboxes);
        TextResult result(std::move(text), std::move(generated),
                          milliseconds(prepared, first_token), milliseconds(first_token, finished));
        result.setup_ms = milliseconds(started, preprocessed);
        return result;
    } catch (...) {
        if (sync_failed || !encoder_->ok() || !cross_kv_->ok() || !decoder_->ok())
            unusable_ = true;
        if (gpu_submitted) {
            const cudaError_t dec_sync = cudaStreamSynchronize(decoder_->stream());
            const cudaError_t kv_sync = cudaStreamSynchronize(cross_kv_->stream());
            if (dec_sync != cudaSuccess || kv_sync != cudaSuccess)
                unusable_ = true;
        }
        throw;
    }
}

} // namespace trtmc::mirage
