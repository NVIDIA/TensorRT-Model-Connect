/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// CPU unit tests for families/d1/runtime/plugin.cpp using mock IBackend/ITrtModule.
//   d1_plugin_test BUNDLE
#include "families/d1/runtime/decision.h"
#include "families/d1/runtime/prompt.h"
#include "families/d1/runtime/tokenizer.h"
#include "trtmc/bundle.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"
#include "trtmc/task.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

using trtmc::BackendDualProfileModules;
using trtmc::DType;
using trtmc::IBackend;
using trtmc::ITrtModule;
using trtmc::ModuleCreateOptions;
using trtmc::ModuleExternalBinding;
using trtmc::ProfileShapeSelector;
using trtmc::Tensor;
using trtmc::TensorInfo;
using trtmc::TensorMap;

struct ProfileTriplet {
    std::vector<int64_t> low, opt, high;
};

struct ModuleSpec {
    std::vector<TensorInfo> inputs;
    std::vector<TensorInfo> outputs;
    std::unordered_map<std::string, ProfileTriplet> profiles;
    std::shared_ptr<bool> ok_flag = std::make_shared<bool>(true);
    std::shared_ptr<int> forward_calls = std::make_shared<int>(0);
    std::function<TensorMap(const TensorMap&)> forward_fn;
};

class FakeModule final : public ITrtModule {
  public:
    explicit FakeModule(ModuleSpec spec, cudaStream_t stream)
        : spec_(std::move(spec)), stream_(stream) {
        for (const auto& t : spec_.inputs)
            tensors_[t.name] = t;
        for (const auto& t : spec_.outputs)
            tensors_[t.name] = t;
    }

    TensorMap forward(const TensorMap& inputs) override {
        ++(*spec_.forward_calls);
        return spec_.forward_fn(inputs);
    }
    trtmc::DeviceTensorMap forward_device(const trtmc::DeviceTensorMap&) override {
        throw std::logic_error("unused");
    }
    void forward_device_async(const trtmc::DeviceTensorMap&) override {
        throw std::logic_error("unused");
    }
    void forward_async(const TensorMap&) override { throw std::logic_error("unused"); }
    void sync() override {}

    cudaStream_t stream() const override { return stream_; }
    void enable_cuda_graph() override {}
    bool cuda_graph_active() const override { return false; }
    bool cuda_graph_captured() const override { return false; }
    int32_t profile_idx() const override { return 0; }
    std::vector<TensorInfo> input_info() const override { return spec_.inputs; }
    std::vector<TensorInfo> output_info() const override { return spec_.outputs; }
    bool has_input(const std::string& name) const override {
        auto it = tensors_.find(name);
        return it != tensors_.end() && it->second.is_input;
    }
    bool has_output(const std::string& name) const override {
        auto it = tensors_.find(name);
        return it != tensors_.end() && !it->second.is_input;
    }
    DType tensor_dtype(const std::string& name) const override { return tensors_.at(name).dtype; }
    std::vector<int64_t> tensor_shape(const std::string& name) const override {
        return tensors_.at(name).shape;
    }
    std::vector<int64_t> input_profile_shape(const std::string& name, int32_t profile_idx,
                                             ProfileShapeSelector selector) const override {
        if (profile_idx != 0)
            return {};
        auto it = spec_.profiles.find(name);
        if (it == spec_.profiles.end())
            return {};
        switch (selector) {
        case ProfileShapeSelector::kMin:
            return it->second.low;
        case ProfileShapeSelector::kOpt:
            return it->second.opt;
        case ProfileShapeSelector::kMax:
            return it->second.high;
        }
        return {};
    }
    int32_t optimization_profile_count() const override { return 1; }
    void* device_ptr(const std::string&) const override { return nullptr; }
    void bind_external(const std::string&, void*) override {}
    void bind_external(const std::string&, void*, const std::vector<int64_t>&) override {}
    int32_t input_rank(const std::string& name) const override {
        return static_cast<int32_t>(tensors_.at(name).shape.size());
    }
    bool input_is_dynamic(const std::string& name) const override {
        auto it = spec_.profiles.find(name);
        if (it == spec_.profiles.end())
            return false;
        return it->second.low != it->second.high;
    }
    void reset_execution_context() override {}
    void set_timing_label(std::string) override {}
    bool ok() const override { return *spec_.ok_flag; }
    void keep_alive(std::shared_ptr<void>) override {}

  private:
    ModuleSpec spec_;
    cudaStream_t stream_;
    std::unordered_map<std::string, TensorInfo> tensors_;
};

class FakeBackend final : public IBackend {
  public:
    FakeBackend(ModuleSpec vision, ModuleSpec backbone)
        : vision_(std::move(vision)), backbone_(std::move(backbone)) {}

    std::unique_ptr<ITrtModule> create_module(const void* plan_data, size_t plan_size,
                                              const ModuleCreateOptions& options) override {
        const std::string tag(static_cast<const char*>(plan_data), plan_size);
        cudaStream_t stream =
            options.stream ? options.stream : reinterpret_cast<cudaStream_t>(std::uintptr_t{1});
        if (tag == "vision")
            return std::make_unique<FakeModule>(vision_, stream);
        if (tag == "backbone")
            return std::make_unique<FakeModule>(backbone_, stream);
        throw std::runtime_error("unexpected plan tag: " + tag);
    }
    std::unique_ptr<ITrtModule>
    create_module_prebound(const void*, size_t, const ModuleCreateOptions&,
                           const std::vector<ModuleExternalBinding>&) override {
        throw std::logic_error("unused");
    }
    BackendDualProfileModules create_dual_profile_modules(const void*, size_t,
                                                          const ModuleCreateOptions&) override {
        throw std::logic_error("unused");
    }
    const char* name() const override { return "trt"; }

  private:
    ModuleSpec vision_;
    ModuleSpec backbone_;
};

struct Dimensions {
    int64_t text_width;
    int64_t head_dim;
    int64_t vocab_size;
    int64_t vision_width;
    int64_t patch_values;
    int64_t max_patches;
    int64_t max_seq;
};

Dimensions read_dims(const trtmc::BundleReader& reader) {
    const auto bytes = reader.read_section("runtime.json");
    const auto cfg = nlohmann::json::parse(bytes.begin(), bytes.end());
    const int64_t width = cfg.at("text").at("hidden_size").get<int64_t>();
    const int64_t heads = cfg.at("text").at("num_attention_heads").get<int64_t>();
    return {width,
            width / heads,
            cfg.at("text").at("vocab_size").get<int64_t>(),
            cfg.at("vision").at("hidden_size").get<int64_t>(),
            cfg.at("vision").at("patch_values").get<int64_t>(),
            cfg.at("image").at("max_patches").get<int64_t>(),
            cfg.at("max_sequence_length").get<int64_t>()};
}

struct Buffers {
    std::vector<uint16_t> vision_out;
    std::vector<float> logits_out;
};

ModuleSpec make_vision_spec(const Dimensions& d, Buffers& buf, bool transpose_output = false) {
    ModuleSpec s;
    s.inputs = {{"patches", {d.max_patches, d.patch_values}, DType::kFloat32, true},
                {"positions", {d.max_patches, d.vision_width}, DType::kBFloat16, true},
                {"unshuffle", {d.max_patches}, DType::kInt32, true}};
    s.outputs = {{"image_features", {d.max_patches / 4, d.text_width}, DType::kBFloat16, false}};
    s.profiles["patches"] = {
        {4, d.patch_values}, {d.max_patches, d.patch_values}, {d.max_patches, d.patch_values}};
    s.profiles["positions"] = {
        {4, d.vision_width}, {d.max_patches, d.vision_width}, {d.max_patches, d.vision_width}};
    s.profiles["unshuffle"] = {{4}, {d.max_patches}, {d.max_patches}};
    s.forward_fn = [&buf, d, transpose_output](const TensorMap& inputs) -> TensorMap {
        const int64_t rows = inputs.at("patches").shape.at(0) / 4;
        buf.vision_out.assign(static_cast<std::size_t>(rows * d.text_width), 0);
        const std::vector<int64_t> shape = transpose_output
                                               ? std::vector<int64_t>{d.text_width, rows}
                                               : std::vector<int64_t>{rows, d.text_width};
        return {{"image_features", Tensor{buf.vision_out.data(), shape, DType::kBFloat16}}};
    };
    return s;
}

ModuleSpec make_backbone_spec(const Dimensions& d, Buffers& buf, bool transpose_output = false) {
    ModuleSpec s;
    const int64_t opt = std::min<int64_t>(512, d.max_seq);
    s.inputs = {{"hidden_states", {d.max_seq, d.text_width}, DType::kBFloat16, true},
                {"rope_cos", {d.max_seq, 1, d.head_dim}, DType::kFloat32, true},
                {"rope_sin", {d.max_seq, 1, d.head_dim}, DType::kFloat32, true},
                {"last_index", {1}, DType::kInt32, true}};
    s.outputs = {{"logits", {1, d.vocab_size}, DType::kFloat32, false}};
    s.profiles["hidden_states"] = {
        {1, d.text_width}, {opt, d.text_width}, {d.max_seq, d.text_width}};
    s.profiles["rope_cos"] = {{1, 1, d.head_dim}, {opt, 1, d.head_dim}, {d.max_seq, 1, d.head_dim}};
    s.profiles["rope_sin"] = {{1, 1, d.head_dim}, {opt, 1, d.head_dim}, {d.max_seq, 1, d.head_dim}};
    s.profiles["last_index"] = {{1}, {1}, {1}};
    s.forward_fn = [&buf, d, transpose_output](const TensorMap&) -> TensorMap {
        buf.logits_out.assign(static_cast<std::size_t>(d.vocab_size), 0.0F);
        const std::vector<int64_t> shape = transpose_output ? std::vector<int64_t>{d.vocab_size, 1}
                                                            : std::vector<int64_t>{1, d.vocab_size};
        return {{"logits", Tensor{buf.logits_out.data(), shape, DType::kFloat32}}};
    };
    return s;
}

trtmc::StructuredDecisionRequest text_request() {
    trtmc::StructuredDecisionRequest req;
    req.document = R"({"state":"hello","questions":{"q":{"type":"noul","instructions":"Ok?"}}})";
    return req;
}

trtmc::StructuredDecisionRequest image_request() {
    trtmc::StructuredDecisionRequest req = text_request();
    trtmc::ImageResult img;
    img.width = 16;
    img.height = 16;
    img.channels = 3;
    img.num_frames = 1;
    img.pixels.assign(16U * 16U * 3U, 128.0F);
    req.images.push_back(std::move(img));
    return req;
}

template <typename Exc, typename Fn>
void expect_throw(const char* label, const std::string& needle, Fn&& fn) {
    try {
        fn();
    } catch (const Exc& err) {
        if (std::string(err.what()).find(needle) == std::string::npos)
            throw std::runtime_error(std::string(label) + ": unexpected message: " + err.what());
        return;
    }
    throw std::runtime_error(std::string(label) + ": expected exception containing '" + needle +
                             "'");
}

void require(bool cond, const char* what) {
    if (!cond)
        throw std::runtime_error(std::string("assertion failed: ") + what);
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 2 && argc != 3)
            throw std::invalid_argument("usage: d1_plugin_test BUNDLE [BAD_SECTION_BUNDLE]");
        trtmc::BundleReader reader(argv[1]);
        const auto d = read_dims(reader);
        Buffers buf;

        // 1. Valid load + text and image decide.
        {
            auto v = make_vision_spec(d, buf);
            auto b = make_backbone_spec(d, buf);
            auto v_calls = v.forward_calls;
            auto b_calls = b.forward_calls;
            FakeBackend backend(std::move(v), std::move(b));
            std::unique_ptr<trtmc::ITask> task(trtmc_create_family({reader, backend, 0}));
            auto* model = dynamic_cast<trtmc::IStructuredDecision*>(task.get());
            require(model != nullptr, "structured_decision interface");
            const auto r1 = model->decide(text_request());
            require(r1.input_tokens > 0 && *v_calls == 0 && *b_calls == 1, "text request calls");
            const auto r2 = model->decide(image_request());
            require(r2.input_tokens > r1.input_tokens && *v_calls == 1 && *b_calls == 2,
                    "image request calls");
        }

        // 2. Shared stream failure on vision blocks a subsequent text-only decoder call.
        {
            auto v = make_vision_spec(d, buf);
            auto b = make_backbone_spec(d, buf);
            auto v_ok = v.ok_flag;
            auto b_calls = b.forward_calls;
            FakeBackend backend(std::move(v), std::move(b));
            std::unique_ptr<trtmc::ITask> task(trtmc_create_family({reader, backend, 0}));
            auto* model = dynamic_cast<trtmc::IStructuredDecision*>(task.get());
            *v_ok = false;
            expect_throw<std::runtime_error>("vision failure blocks backbone", "unusable",
                                             [&] { model->decide(text_request()); });
            require(*b_calls == 0, "backbone must not be called after vision stream failure");
        }

        // 3. Shared stream failure on backbone blocks a subsequent vision call.
        {
            auto v = make_vision_spec(d, buf);
            auto b = make_backbone_spec(d, buf);
            auto b_ok = b.ok_flag;
            auto v_calls = v.forward_calls;
            FakeBackend backend(std::move(v), std::move(b));
            std::unique_ptr<trtmc::ITask> task(trtmc_create_family({reader, backend, 0}));
            auto* model = dynamic_cast<trtmc::IStructuredDecision*>(task.get());
            *b_ok = false;
            expect_throw<std::runtime_error>("backbone failure blocks vision", "unusable",
                                             [&] { model->decide(image_request()); });
            require(*v_calls == 0, "vision must not be called after backbone stream failure");
        }

        // 4. Fixed profile axes beyond axis 0 are validated at kMin, kOpt, and kMax.
        for (int which = 0; which < 3; ++which) {
            auto v = make_vision_spec(d, buf);
            auto b = make_backbone_spec(d, buf);
            auto& p = v.profiles["patches"];
            (which == 0 ? p.low : which == 1 ? p.opt : p.high)[1] = d.patch_values + 1;
            FakeBackend backend(std::move(v), std::move(b));
            expect_throw<std::invalid_argument>(
                "vision fixed axis mismatch", "profile has unexpected dimensions", [&] {
                    std::unique_ptr<trtmc::ITask> task(trtmc_create_family({reader, backend, 0}));
                });
        }
        {
            auto v = make_vision_spec(d, buf);
            auto b = make_backbone_spec(d, buf);
            b.profiles["rope_cos"].opt[2] = d.head_dim + 2;
            FakeBackend backend(std::move(v), std::move(b));
            expect_throw<std::invalid_argument>(
                "decoder fixed axis mismatch", "profile has unexpected dimensions", [&] {
                    std::unique_ptr<trtmc::ITask> task(trtmc_create_family({reader, backend, 0}));
                });
        }

        // 5. Vision output row count at maximum profile must equal max_patches / 4.
        {
            auto v = make_vision_spec(d, buf);
            auto b = make_backbone_spec(d, buf);
            v.outputs[0].shape = {d.max_patches / 4 + 1, d.text_width};
            FakeBackend backend(std::move(v), std::move(b));
            expect_throw<std::invalid_argument>(
                "vision max-profile output rows mismatch", "another type or shape", [&] {
                    std::unique_ptr<trtmc::ITask> task(trtmc_create_family({reader, backend, 0}));
                });
        }

        // 6. Transposed vision output (same numel, wrong shape) is rejected per call.
        {
            auto v = make_vision_spec(d, buf, /*transpose_output=*/true);
            auto b = make_backbone_spec(d, buf);
            FakeBackend backend(std::move(v), std::move(b));
            std::unique_ptr<trtmc::ITask> task(trtmc_create_family({reader, backend, 0}));
            auto* model = dynamic_cast<trtmc::IStructuredDecision*>(task.get());
            expect_throw<std::runtime_error>("transposed vision output", "unexpected feature shape",
                                             [&] { model->decide(image_request()); });
        }

        // 7. Transposed decoder output (same numel, wrong shape) is rejected per call.
        {
            auto v = make_vision_spec(d, buf);
            auto b = make_backbone_spec(d, buf, /*transpose_output=*/true);
            FakeBackend backend(std::move(v), std::move(b));
            std::unique_ptr<trtmc::ITask> task(trtmc_create_family({reader, backend, 0}));
            auto* model = dynamic_cast<trtmc::IStructuredDecision*>(task.get());
            expect_throw<std::runtime_error>("transposed decoder output", "unexpected logits shape",
                                             [&] { model->decide(text_request()); });
        }

        // 8. Wrong embedding.bin section length is rejected from bundle metadata before reading
        //    any bytes of the payload (copy into a private scratch file inside the fixture's own
        //    directory and write directly through the mkstemp descriptor so caller-supplied paths
        //    are never mutated and the file is never reopened by pathname for writing).
        if (argc == 3) {
            const std::filesystem::path fixture_path(argv[2]);
            const std::filesystem::path scratch_dir = fixture_path.parent_path().empty()
                                                          ? std::filesystem::path(".")
                                                          : fixture_path.parent_path();
            std::string tmpl = (scratch_dir / "d1_bad_emb_XXXXXX").string();
            const int tmp_fd = ::mkstemp(tmpl.data());
            if (tmp_fd < 0)
                throw std::runtime_error("cannot create private temporary bundle copy");
            struct TempFileGuard {
                std::string path;
                int fd;
                ~TempFileGuard() {
                    if (fd >= 0)
                        ::close(fd);
                    std::error_code ec;
                    std::filesystem::remove(path, ec);
                }
            } temp_copy{tmpl, tmp_fd};
            std::size_t total = 0;
            {
                std::ifstream src(fixture_path, std::ios::binary);
                if (!src)
                    throw std::runtime_error("cannot open bad embedding fixture");
                char chunk[65536];
                while (src.read(chunk, sizeof(chunk)) || src.gcount() > 0) {
                    const std::size_t count = static_cast<std::size_t>(src.gcount());
                    std::size_t written = 0;
                    while (written < count) {
                        const ssize_t n = ::write(temp_copy.fd, chunk + written, count - written);
                        if (n < 0) {
                            if (errno == EINTR)
                                continue;
                            throw std::runtime_error(
                                "cannot populate private temporary bundle copy");
                        }
                        written += static_cast<std::size_t>(n);
                    }
                    total += count;
                }
                if (!src.eof())
                    throw std::runtime_error("cannot read bad embedding fixture");
            }
            trtmc::BundleReader bad_reader(temp_copy.path);
            if (total == 0 || ::ftruncate(temp_copy.fd, static_cast<off_t>(total - 1)) != 0)
                throw std::runtime_error("cannot truncate private temporary bundle copy");
            auto v = make_vision_spec(d, buf);
            auto b = make_backbone_spec(d, buf);
            FakeBackend backend(std::move(v), std::move(b));
            expect_throw<std::invalid_argument>(
                "wrong embedding section size", "embedding.bin has the wrong size", [&] {
                    std::unique_ptr<trtmc::ITask> task(
                        trtmc_create_family({bad_reader, backend, 0}));
                });
        }

        // 9. Option probabilities are computed from max-pooled raw logits before
        // vocabulary-relative log-prob rounding can collapse distinct options.
        {
            const auto tok_bytes = reader.read_section("tokenizer.json");
            const trtmc::d1::Tokenizer tokenizer(std::string_view(
                reinterpret_cast<const char*>(tok_bytes.data()), tok_bytes.size()));
            trtmc::StructuredDecisionRequest req;
            req.document =
                R"({"state":"hello","questions":{"q":{"type":"choice","instructions":"Pick one","criteria":{"first":"first option","second":"second option"}}}})";
            const auto record = trtmc::d1::parse_record(req.document);
            const auto groups = trtmc::d1::readout_groups(tokenizer, record.questions.at(0));
            const auto spaced_alias = tokenizer.encode(" B");
            require(groups.size() == 2 && !groups[0].empty() && groups[1].size() >= 2 &&
                        spaced_alias.size() == 1 && spaced_alias[0] != groups[1].front() &&
                        std::find(groups[1].begin(), groups[1].end(), spaced_alias[0]) !=
                            groups[1].end(),
                    "choice readout groups include distinct spaced alias");
            std::unordered_set<std::int32_t> used;
            for (const auto& g : groups)
                used.insert(g.begin(), g.end());
            std::int32_t unrelated = -1;
            for (std::int32_t id = 0; id < static_cast<std::int32_t>(d.vocab_size); ++id) {
                if (used.find(id) == used.end()) {
                    unrelated = id;
                    break;
                }
            }
            require(unrelated >= 0, "unrelated vocab token");

            auto v = make_vision_spec(d, buf);
            auto b = make_backbone_spec(d, buf);
            const auto winning_alias = spaced_alias[0];
            b.forward_fn = [&buf, d, groups, winning_alias,
                            unrelated](const TensorMap&) -> TensorMap {
                buf.logits_out.assign(static_cast<std::size_t>(d.vocab_size), 0.0F);
                for (const auto id : groups[0])
                    buf.logits_out.at(static_cast<std::size_t>(id)) = 0.0F;
                for (const auto id : groups[1])
                    buf.logits_out.at(static_cast<std::size_t>(id)) = -1.0F;
                // Put the winning logit on the distinct spaced alias so max-pooling is tested.
                buf.logits_out.at(static_cast<std::size_t>(winning_alias)) = 1.0F;
                buf.logits_out.at(static_cast<std::size_t>(unrelated)) = 33554432.0F; // 2^25
                return {
                    {"logits", Tensor{buf.logits_out.data(), {1, d.vocab_size}, DType::kFloat32}}};
            };
            FakeBackend backend(std::move(v), std::move(b));
            std::unique_ptr<trtmc::ITask> task(trtmc_create_family({reader, backend, 0}));
            auto* model = dynamic_cast<trtmc::IStructuredDecision*>(task.get());
            require(model != nullptr, "structured_decision interface");
            const auto res = model->decide(req);
            require(res.scores.size() == 1 && res.scores[0].probabilities.size() == 2 &&
                        res.scores[0].logits.size() == 2,
                    "large-logit decision scores shape");
            const double expected_p1 = 1.0 / (1.0 + std::exp(-1.0));
            require(std::fabs(res.scores[0].probabilities[1] - static_cast<float>(expected_p1)) <
                        1e-4F,
                    "second option probability preserves logit gap");
            require(std::fabs(res.scores[0].probabilities[0] -
                              static_cast<float>(1.0 - expected_p1)) < 1e-4F,
                    "first option probability preserves logit gap");
            const auto doc = nlohmann::json::parse(res.document);
            require(doc.at("answers").at("q").at("choice") == "second", "second option wins");
            require(std::isfinite(res.scores[0].logits[0]) && res.scores[0].logits[0] < -3.0e7F &&
                        std::isfinite(res.scores[0].logits[1]) && res.scores[0].logits[1] < -3.0e7F,
                    "vocabulary-relative log-probabilities preserved");

            // 10. Vocabulary-relative log-probabilities preserve tail mass from thousands of tokens
            // 17 logits below the maximum (double-precision log-sum-exp vs FP32 accumulation loss).
            auto v10 = make_vision_spec(d, buf);
            auto b10 = make_backbone_spec(d, buf);
            b10.forward_fn = [&buf, d, groups](const TensorMap&) -> TensorMap {
                buf.logits_out.assign(static_cast<std::size_t>(d.vocab_size), -17.0F);
                buf.logits_out.at(static_cast<std::size_t>(groups[0].front())) = 0.0F;
                buf.logits_out.at(static_cast<std::size_t>(groups[1].front())) = -17.0F;
                return {
                    {"logits", Tensor{buf.logits_out.data(), {1, d.vocab_size}, DType::kFloat32}}};
            };
            FakeBackend backend10(std::move(v10), std::move(b10));
            std::unique_ptr<trtmc::ITask> task10(trtmc_create_family({reader, backend10, 0}));
            auto* model10 = dynamic_cast<trtmc::IStructuredDecision*>(task10.get());
            require(model10 != nullptr, "structured_decision interface (tail mass)");
            const auto res10 = model10->decide(req);
            require(res10.scores.size() == 1 && res10.scores[0].logits.size() == 2,
                    "tail-mass decision scores shape");
            const double expected_log_sum =
                std::log(1.0 + static_cast<double>(d.vocab_size - 1) * std::exp(-17.0));
            require(std::fabs(static_cast<double>(res10.scores[0].logits[0]) -
                              (-expected_log_sum)) < 1e-5,
                    "tail mass preserved in top option log-probability");
            require(std::fabs(static_cast<double>(res10.scores[0].logits[1]) -
                              (-17.0 - expected_log_sum)) < 1e-5,
                    "tail mass preserved in second option log-probability");
            const double s_top =
                std::max<double>(res10.scores[0].logits[0], res10.scores[0].logits[1]);
            const double e0 = std::exp(static_cast<double>(res10.scores[0].logits[0]) - s_top);
            const double e1 = std::exp(static_cast<double>(res10.scores[0].logits[1]) - s_top);
            require(
                std::fabs(e0 / (e0 + e1) - static_cast<double>(res10.scores[0].probabilities[0])) <=
                        1e-6 &&
                    std::fabs(e1 / (e0 + e1) -
                              static_cast<double>(res10.scores[0].probabilities[1])) <= 1e-6,
                "probabilities match softmax of returned FP32 log-probabilities in normal range");

            // 11. Non-finite BF16 vision features are rejected before invoking the decoder.
            auto v11 = make_vision_spec(d, buf);
            auto b11 = make_backbone_spec(d, buf);
            auto b11_calls = b11.forward_calls;
            v11.forward_fn = [&buf, d](const TensorMap& inputs) -> TensorMap {
                const int64_t rows = inputs.at("patches").shape.at(0) / 4;
                buf.vision_out.assign(static_cast<std::size_t>(rows * d.text_width), 0);
                buf.vision_out.at(0) = 0x7FC0U; // BF16 quiet NaN
                return {{"image_features",
                         Tensor{buf.vision_out.data(), {rows, d.text_width}, DType::kBFloat16}}};
            };
            FakeBackend backend11(std::move(v11), std::move(b11));
            std::unique_ptr<trtmc::ITask> task11(trtmc_create_family({reader, backend11, 0}));
            auto* model11 = dynamic_cast<trtmc::IStructuredDecision*>(task11.get());
            require(model11 != nullptr, "structured_decision interface (non-finite vision)");
            expect_throw<std::runtime_error>("non-finite vision feature", "non-finite feature",
                                             [&] { model11->decide(image_request()); });
            require(*b11_calls == 0, "decoder must not run on non-finite vision features");

            // 12. Multi-question record with attached images rejects literal <image> in a suffix.
            trtmc::StructuredDecisionRequest bad_multi = image_request();
            bad_multi.document =
                R"({"state":"hello","questions":{"q1":{"type":"noul","instructions":"See <image>?"},"q2":{"type":"noul","instructions":"Ok?"}}})";
            expect_throw<std::invalid_argument>("multi-question suffix image marker",
                                                "more <image> markers than images",
                                                [&] { model11->decide(bad_multi); });
            require(*b11_calls == 0, "decoder must not run on invalid suffix image marker");

            // 13. Non-finite BF16 embedding row is rejected before invoking the decoder.
            const auto rt_bytes = reader.read_section("runtime.json");
            auto rt = trtmc::d1::parse_runtime(
                std::string_view(reinterpret_cast<const char*>(rt_bytes.data()), rt_bytes.size()),
                std::string_view(reinterpret_cast<const char*>(tok_bytes.data()),
                                 tok_bytes.size()));
            rt.embedding.assign(static_cast<std::size_t>(rt.vocab_size * rt.text_width), 0);
            const auto plan = trtmc::d1::plan_passes(rt, record, {});
            rt.embedding.at(static_cast<std::size_t>(plan.passes[0].ids[0]) *
                            static_cast<std::size_t>(rt.text_width)) = 0x7FC0U; // BF16 quiet NaN
            expect_throw<std::runtime_error>(
                "non-finite embedding row", "embedding table contains a non-finite value",
                [&] { (void)trtmc::d1::embed(rt, plan.passes[0], plan.image_positions, {}); });
        }

        std::cout << "d1_plugin_test OK\n";
        return 0;
    } catch (const std::exception& err) {
        std::cerr << err.what() << '\n';
        return 1;
    }
}
