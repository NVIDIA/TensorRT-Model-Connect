/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/roformer/runtime/config.h"
#include "families/roformer/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#if defined(__SANITIZE_ADDRESS__)
#include <sanitizer/asan_interface.h>
#endif

namespace {

using namespace trtmc;
using trtmc::roformer::parse_runtime_config;
using trtmc::roformer::RoFormerPipeline;
using trtmc::roformer::RuntimeConfig;
using trtmc::roformer::SmilesSpeTokenizer;

void require(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}

template <typename Ex, typename Fn>
void require_throws(Fn&& fn, std::string_view substr, const char* label) {
    try {
        fn();
    } catch (const Ex& err) {
        if (std::string_view(err.what()).find(substr) != std::string_view::npos)
            return;
        throw std::runtime_error(std::string(label) + ": wrong message: " + err.what());
    }
    throw std::runtime_error(std::string(label) + ": did not throw expected exception");
}

std::string valid_vocab_8() {
    return "[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nC\nN\nO\n";
}

std::string valid_splits() {
    return "C N\n";
}

RuntimeConfig make_cfg(std::int32_t seq_len = 6, std::int32_t vocab = 8) {
    RuntimeConfig c;
    c.sequence_length = seq_len;
    c.vocab_size = vocab;
    c.pad_token_id = 0;
    c.unk_token_id = 1;
    c.cls_token_id = 2;
    c.sep_token_id = 3;
    c.mask_token_id = 4;
    c.vocabulary_id = "roformer";
    return c;
}

class RecordingModule final : public ITrtModule {
  public:
    RecordingModule(std::int64_t seq_len, std::int64_t vocab, float bad_value = 0.0f,
                    bool inject_bad = false)
        : seq_len_(seq_len), vocab_(vocab),
          logits_(static_cast<std::size_t>(seq_len * vocab), 0.0f), bad_value_(bad_value),
          inject_bad_(inject_bad) {}

    TensorMap forward(const TensorMap& inputs) override {
        const auto& ids = inputs.at("input_ids");
        const auto& mask = inputs.at("attention_mask");
        const auto* id_ptr = static_cast<const std::int32_t*>(ids.data);
        const auto* m_ptr = static_cast<const std::int32_t*>(mask.data);
        last_ids_.assign(id_ptr, id_ptr + seq_len_);
        last_mask_.assign(m_ptr, m_ptr + seq_len_);

        for (std::int64_t pos = 0; pos < seq_len_; ++pos) {
            for (std::int64_t v = 0; v < vocab_; ++v) {
                logits_[static_cast<std::size_t>(pos * vocab_ + v)] =
                    static_cast<float>(pos * 100 + v) + static_cast<float>(last_ids_[pos]) * 0.1f;
            }
        }
        if (inject_bad_)
            logits_[0] = bad_value_;

        return {{"logits", {logits_.data(), {seq_len_, vocab_}, DType::kFloat32}}};
    }

    DeviceTensorMap forward_device(const DeviceTensorMap&) override {
        throw std::logic_error("unexpected forward_device");
    }
    void forward_device_async(const DeviceTensorMap&) override {}
    void forward_async(const TensorMap&) override {}
    void sync() override {}
    cudaStream_t stream() const override { return nullptr; }
    void enable_cuda_graph() override {}
    bool cuda_graph_active() const override { return false; }
    bool cuda_graph_captured() const override { return false; }
    int32_t profile_idx() const override { return 0; }
    std::vector<TensorInfo> input_info() const override { return std::vector<TensorInfo>(2); }
    std::vector<TensorInfo> output_info() const override { return std::vector<TensorInfo>(1); }
    bool has_input(const std::string& name) const override {
        return name == "input_ids" || name == "attention_mask";
    }
    bool has_output(const std::string& name) const override { return name == "logits"; }
    DType tensor_dtype(const std::string& name) const override {
        return name == "logits" ? DType::kFloat32 : DType::kInt32;
    }
    std::vector<int64_t> tensor_shape(const std::string& name) const override {
        return name == "logits" ? std::vector<int64_t>{seq_len_, vocab_}
                                : std::vector<int64_t>{seq_len_};
    }
    std::vector<int64_t> input_profile_shape(const std::string&, int32_t,
                                             ProfileShapeSelector) const override {
        return {seq_len_};
    }
    int32_t optimization_profile_count() const override { return 1; }
    void* device_ptr(const std::string&) const override { return nullptr; }
    void bind_external(const std::string&, void*) override {}
    void bind_external(const std::string&, void*, const std::vector<int64_t>&) override {}
    int32_t input_rank(const std::string&) const override { return 1; }
    bool input_is_dynamic(const std::string&) const override { return false; }
    void reset_execution_context() override {}
    void set_timing_label(std::string) override {}
    bool ok() const override { return true; }
    void keep_alive(std::shared_ptr<void>) override {}

    const std::vector<std::int32_t>& last_ids() const { return last_ids_; }
    const std::vector<std::int32_t>& last_mask() const { return last_mask_; }

  private:
    std::int64_t seq_len_;
    std::int64_t vocab_;
    std::vector<float> logits_;
    std::vector<std::int32_t> last_ids_;
    std::vector<std::int32_t> last_mask_;
    float bad_value_;
    bool inject_bad_;
};

struct FailProbe {
    int calls{0};
    int syncs{0};
    bool inputs_live_during_sync{false};
    bool sync_fails{false};
#if defined(__SANITIZE_ADDRESS__)
    bool inputs_live_at_teardown{false};
#endif
};

class FailingModule final : public ITrtModule {
  public:
    explicit FailingModule(FailProbe& probe) : probe_(probe) {}

#if defined(__SANITIZE_ADDRESS__)
    ~FailingModule() override {
        if (probe_.sync_fails && probe_.syncs == 1) {
            probe_.inputs_live_at_teardown =
                !__asan_address_is_poisoned(ids_) && !__asan_address_is_poisoned(mask_);
        }
    }
#endif

    TensorMap forward(const TensorMap& inputs) override {
        ++probe_.calls;
        ids_ = static_cast<const std::int32_t*>(inputs.at("input_ids").data);
        mask_ = static_cast<const std::int32_t*>(inputs.at("attention_mask").data);
        throw std::runtime_error("enqueue failed");
    }

    void sync() override {
        ++probe_.syncs;
        probe_.inputs_live_during_sync = (ids_[0] == 2 && mask_[0] == 1);
        if (probe_.sync_fails)
            throw std::runtime_error("sync failed");
    }

    DeviceTensorMap forward_device(const DeviceTensorMap&) override {
        throw std::logic_error("unexpected forward_device");
    }
    void forward_device_async(const DeviceTensorMap&) override {}
    void forward_async(const TensorMap&) override {}
    cudaStream_t stream() const override { return nullptr; }
    void enable_cuda_graph() override {}
    bool cuda_graph_active() const override { return false; }
    bool cuda_graph_captured() const override { return false; }
    int32_t profile_idx() const override { return 0; }
    std::vector<TensorInfo> input_info() const override { return std::vector<TensorInfo>(2); }
    std::vector<TensorInfo> output_info() const override { return std::vector<TensorInfo>(1); }
    bool has_input(const std::string& n) const override {
        return n == "input_ids" || n == "attention_mask";
    }
    bool has_output(const std::string& n) const override { return n == "logits"; }
    DType tensor_dtype(const std::string& n) const override {
        return n == "logits" ? DType::kFloat32 : DType::kInt32;
    }
    std::vector<int64_t> tensor_shape(const std::string& n) const override {
        return n == "logits" ? std::vector<int64_t>{6, 8} : std::vector<int64_t>{6};
    }
    std::vector<int64_t> input_profile_shape(const std::string&, int32_t,
                                             ProfileShapeSelector) const override {
        return {6};
    }
    int32_t optimization_profile_count() const override { return 1; }
    void* device_ptr(const std::string&) const override { return nullptr; }
    void bind_external(const std::string&, void*) override {}
    void bind_external(const std::string&, void*, const std::vector<int64_t>&) override {}
    int32_t input_rank(const std::string&) const override { return 1; }
    bool input_is_dynamic(const std::string&) const override { return false; }
    void reset_execution_context() override {}
    void set_timing_label(std::string) override {}
    bool ok() const override { return true; }
    void keep_alive(std::shared_ptr<void>) override {}

  private:
    FailProbe& probe_;
    const std::int32_t* ids_{nullptr};
    const std::int32_t* mask_{nullptr};
};

void test_runtime_config_strictness() {
    const std::string good = R"({
      "sequence_length": 128,
      "vocab_size": 586,
      "pad_token_id": 0,
      "unk_token_id": 1,
      "cls_token_id": 2,
      "sep_token_id": 3,
      "mask_token_id": 4,
      "vocabulary_id": "roformer"
    })";
    const auto cfg = parse_runtime_config(good);
    require(cfg.sequence_length == 128 && cfg.vocab_size == 586 && cfg.mask_token_id == 4,
            "valid config parse mismatch");

    // Raw NUL rejected
    std::string with_nul = good;
    with_nul.push_back('\0');
    require_throws<std::invalid_argument>([&] { (void)parse_runtime_config(with_nul); }, "NUL",
                                          "NUL in runtime.json");

    // Duplicate key rejected
    require_throws<std::invalid_argument>(
        [] {
            (void)parse_runtime_config(
                R"({"sequence_length":128,"sequence_length":128,"vocab_size":8,"pad_token_id":0,"unk_token_id":1,"cls_token_id":2,"sep_token_id":3,"mask_token_id":4,"vocabulary_id":"roformer"})");
        },
        "Duplicate", "duplicate key");

    // Float truncation rejected (128.5 is not an unsigned integer)
    require_throws<std::invalid_argument>(
        [] {
            (void)parse_runtime_config(
                R"({"sequence_length":128.5,"vocab_size":8,"pad_token_id":0,"unk_token_id":1,"cls_token_id":2,"sep_token_id":3,"mask_token_id":4,"vocabulary_id":"roformer"})");
        },
        "sequence_length", "float sequence_length");

    // Negative / colliding special IDs and oversized logits element budget rejected
    require_throws<std::invalid_argument>(
        [] {
            (void)parse_runtime_config(
                R"({"sequence_length":8,"vocab_size":8,"pad_token_id":0,"unk_token_id":1,"cls_token_id":2,"sep_token_id":3,"mask_token_id":0,"vocabulary_id":"roformer"})");
        },
        "distinct", "colliding pad/mask IDs");
    require_throws<std::invalid_argument>(
        [] {
            (void)parse_runtime_config(
                R"({"sequence_length":16384,"vocab_size":262144,"pad_token_id":0,"unk_token_id":1,"cls_token_id":2,"sep_token_id":3,"mask_token_id":4,"vocabulary_id":"roformer"})");
        },
        "element budget", "oversized logits element budget");
}

void test_pipeline_execution_and_boundaries() {
    const auto cfg = make_cfg(6, 8);
    auto* raw_mod = new RecordingModule(6, 8);
    RoFormerPipeline pipeline(std::unique_ptr<ITrtModule>(raw_mod),
                              SmilesSpeTokenizer::create(valid_vocab_8(), valid_splits(), cfg),
                              cfg);

    // 1. Masked UTF-8 text: "C[MASK]O" -> [CLS(2), C(5), MASK(4), O(7), SEP(3)] padded with 0
    auto masked_res = pipeline.run({internal::TextSource{std::string_view("C[MASK]O")}}, {});
    require(raw_mod->last_ids() == std::vector<std::int32_t>{2, 5, 4, 7, 3, 0},
            "padded input_ids mismatch");
    require(raw_mod->last_mask() == std::vector<std::int32_t>{1, 1, 1, 1, 1, 0},
            "attention_mask mismatch");
    require(masked_res.logits.rows == 1 && masked_res.logits.columns == 8,
            "masked logits shape mismatch");
    require(masked_res.positions.size() == 1 && masked_res.positions[0].token_index == 2 &&
                masked_res.positions[0].token_id == 4,
            "selected mask position mismatch");

    // 2. Unmasked UTF-8 text returns all active positions (0..3 for "CO" -> [CLS, C, O, SEP]);
    // inserted [CLS] and [SEP] positions carry input_index == -1 while body tokens carry 0.
    auto full_res = pipeline.run({internal::TextSource{std::string_view("CO")}}, {});
    require(full_res.logits.rows == 4 && full_res.positions.size() == 4,
            "unmasked row count mismatch");
    require(full_res.positions[0].input_index == -1 && full_res.positions[1].input_index == 0 &&
                full_res.positions[2].input_index == 0 && full_res.positions[3].input_index == -1,
            "UTF-8 unmasked positions must mark inserted CLS and SEP with input_index == -1");
    require(masked_res.positions[0].input_index == 0,
            "literal [MASK] position must keep input_index == 0");

    // 3. Exact max profile length (6 tokens) via Span<const int32_t>; interior PAD (index 2)
    // is masked out (attention_mask[2] == 0) and excluded from unmasked fallback.
    const std::int32_t span_max[]{2, 5, 0, 4, 7, 3};
    auto span_res = pipeline.run({Span<const std::int32_t>(span_max)}, {});
    require(raw_mod->last_mask() == std::vector<std::int32_t>{1, 1, 0, 1, 1, 1},
            "max-length span mask must exclude interior PAD");
    require(span_res.positions.size() == 1 && span_res.positions[0].token_index == 3 &&
                span_res.positions[0].input_index == 0,
            "max-length span selected position mismatch");

    const std::int32_t unmasked_interior_pad[]{2, 5, 0, 7, 3, 0};
    auto unmasked_pad_res = pipeline.run({Span<const std::int32_t>(unmasked_interior_pad)}, {});
    require(raw_mod->last_mask() == std::vector<std::int32_t>{1, 1, 0, 1, 1, 0},
            "unmasked interior PAD attention_mask mismatch");
    require(unmasked_pad_res.logits.rows == 4 && unmasked_pad_res.logits.columns == 8 &&
                unmasked_pad_res.logits.values.size() == 32 &&
                unmasked_pad_res.positions.size() == 4 &&
                unmasked_pad_res.positions[0].input_index == 0 &&
                unmasked_pad_res.positions[3].input_index == 0,
            "unmasked interior PAD logits shape mismatch");
    require(unmasked_pad_res.positions[0].token_index == 0 &&
                unmasked_pad_res.positions[1].token_index == 1 &&
                unmasked_pad_res.positions[2].token_index == 3 &&
                unmasked_pad_res.positions[3].token_index == 4,
            "unmasked fallback must exclude interior and trailing PAD positions");
    const std::size_t expected_rows[]{0, 1, 3, 4};
    for (std::size_t r = 0; r < 4; ++r) {
        const auto pos = expected_rows[r];
        const float expected0 =
            static_cast<float>(pos * 100) + static_cast<float>(unmasked_interior_pad[pos]) * 0.1f;
        require(std::fabs(unmasked_pad_res.logits.values[r * 8] - expected0) < 1e-5f,
                "unmasked fallback copied wrong logits row");
    }

    // 4. Rejects all-pad span, out-of-range ID, and non-finite engine output
    const std::int32_t all_pad[]{0, 0};
    require_throws<std::invalid_argument>(
        [&] { (void)pipeline.run({Span<const std::int32_t>(all_pad)}, {}); }, "non-padding",
        "all-pad span");
    const std::int32_t bad_id[]{2, 8, 3};
    require_throws<std::invalid_argument>(
        [&] { (void)pipeline.run({Span<const std::int32_t>(bad_id)}, {}); }, "outside vocabulary",
        "out-of-range token ID");

    RoFormerPipeline nan_pipeline(
        std::make_unique<RecordingModule>(6, 8, std::numeric_limits<float>::quiet_NaN(), true),
        SmilesSpeTokenizer::create(valid_vocab_8(), valid_splits(), cfg), cfg);
    require_throws<std::runtime_error>(
        [&] { (void)nan_pipeline.run({internal::TextSource{std::string_view("CO")}}, {}); },
        "non-finite", "NaN output rejection");
}

void test_forward_failure_drain_and_retire() {
    const auto cfg = make_cfg(6, 8);
    for (const bool sync_fails : {false, true}) {
        FailProbe probe{};
        probe.sync_fails = sync_fails;
        {
            RoFormerPipeline pipeline(
                std::make_unique<FailingModule>(probe),
                SmilesSpeTokenizer::create(valid_vocab_8(), valid_splits(), cfg), cfg);
            require_throws<std::runtime_error>(
                [&] {
                    (void)pipeline.run({internal::TextSource{std::string_view("C[MASK]O")}}, {});
                },
                "enqueue failed", "initial forward failure");
            require_throws<std::runtime_error>(
                [&] {
                    (void)pipeline.run({internal::TextSource{std::string_view("C[MASK]O")}}, {});
                },
                "unavailable after a failed execution", "retired pipeline rejection");
            require(probe.calls == 1 && probe.syncs == 1 && probe.inputs_live_during_sync,
                    "forward failure did not sync with live upload buffers");
        }
#if defined(__SANITIZE_ADDRESS__)
        require(!sync_fails || probe.inputs_live_at_teardown,
                "failed upload buffers did not outlive module teardown");
#endif
    }
}

class StubBackend final : public IBackend {
  public:
    std::unique_ptr<ITrtModule> create_module(const void*, size_t,
                                              const ModuleCreateOptions&) override {
        return std::make_unique<RecordingModule>(6, 8);
    }
    std::unique_ptr<ITrtModule>
    create_module_prebound(const void*, size_t, const ModuleCreateOptions&,
                           const std::vector<ModuleExternalBinding>&) override {
        throw std::logic_error("unexpected create_module_prebound");
    }
    BackendDualProfileModules create_dual_profile_modules(const void*, size_t,
                                                          const ModuleCreateOptions&) override {
        throw std::logic_error("unexpected create_dual_profile_modules");
    }
    const char* name() const override { return "trt"; }
};

std::string write_test_bundle(const std::string& path,
                              const std::vector<std::pair<std::string, std::string>>& sections) {
    nlohmann::json sec_json = nlohmann::json::object();
    std::string payload;
    std::uint64_t offset = 0;
    for (const auto& [name, bytes] : sections) {
        sec_json[name] = {{"offset", offset}, {"length", static_cast<std::uint64_t>(bytes.size())}};
        payload += bytes;
        offset += static_cast<std::uint64_t>(bytes.size());
    }
    nlohmann::json hdr = {
        {"format", 1},      {"family", "roformer"}, {"task", "masked_text_to_token_scores"},
        {"backend", "trt"}, {"sections", sec_json},
    };
    const std::string hdr_str = hdr.dump();
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    const char magic[8] = {'B', 'U', 'N', 'D', 'L', 'E', '\x01', '\0'};
    out.write(magic, 8);
    std::uint64_t len_le = static_cast<std::uint64_t>(hdr_str.size());
    for (int i = 0; i < 8; ++i) {
        const char b = static_cast<char>((len_le >> (8 * i)) & 0xFFU);
        out.write(&b, 1);
    }
    out.write(hdr_str.data(), static_cast<std::streamsize>(hdr_str.size()));
    out.write(payload.data(), static_cast<std::streamsize>(payload.size()));
    out.close();
    return path;
}

void test_factory_accepts_core_provenance_section() {
    const std::string rt_json =
        R"({"sequence_length":6,"vocab_size":8,"pad_token_id":0,"unk_token_id":1,"cls_token_id":2,"sep_token_id":3,"mask_token_id":4,"vocabulary_id":"roformer-spe-test"})";
    const std::vector<std::pair<std::string, std::string>> base_sections = {
        {"runtime.json", rt_json},
        {"vocab.txt", valid_vocab_8()},
        {"splits.txt", valid_splits()},
        {"model.plan", "PLAN"},
    };
    auto prov_sections = base_sections;
    prov_sections.emplace_back("trtmc.provenance.json", R"({"precision":"fp32"})");

    std::string tmpl = (std::filesystem::current_path() / "roformer_test_XXXXXX").string();
    const char* raw_dir = ::mkdtemp(tmpl.data());
    require(raw_dir != nullptr, "mkdtemp failed in current working directory");
    const std::filesystem::path priv_dir(raw_dir);
    struct DirCleanup {
        std::filesystem::path dir;
        ~DirCleanup() {
            std::error_code ec;
            std::filesystem::remove_all(dir, ec);
        }
    } cleanup{priv_dir};

    const std::string prov_path = (priv_dir / "prov.bundle").string();
    write_test_bundle(prov_path, prov_sections);
    StubBackend backend;
    {
        BundleReader reader(prov_path);
        std::unique_ptr<ITask> task(trtmc_create_family(FamilyContext{reader, backend, 0}));
        require(task != nullptr, "factory must accept 5-section bundle with trtmc.provenance.json");
    }

    auto bad_sections = base_sections;
    bad_sections.emplace_back("unexpected_extra.bin", "X");
    const std::string bad_path = (priv_dir / "bad.bundle").string();
    write_test_bundle(bad_path, bad_sections);
    {
        BundleReader reader(bad_path);
        require_throws<std::invalid_argument>(
            [&] {
                (void)std::unique_ptr<ITask>(
                    trtmc_create_family(FamilyContext{reader, backend, 0}));
            },
            "section count", "unexpected non-core extra section");
    }
}

} // namespace

int main() {
    try {
        test_runtime_config_strictness();
        test_pipeline_execution_and_boundaries();
        test_forward_failure_drain_and_retire();
        test_factory_accepts_core_provenance_section();
    } catch (const std::exception& err) {
        std::cerr << "test_roformer_runtime FAILED: " << err.what() << '\n';
        return 1;
    }
    return 0;
}
