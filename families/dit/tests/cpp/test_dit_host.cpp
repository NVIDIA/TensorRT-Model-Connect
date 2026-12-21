/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/dit/runtime/config_loader.h"
#include "families/dit/runtime/pipeline.h"
#include "families/dit/runtime/scheduler.h"

#include <cfenv>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check(bool cond, const char* msg, int line) {
    if (!cond) {
        std::cerr << "FAIL at line " << line << ": " << msg << '\n';
        std::exit(1);
    }
}

#define ASSERT_TRUE(cond) check((cond), #cond, __LINE__)

template <typename Ex, typename Fn>
void assert_throws(Fn&& fn, int line) {
    bool caught = false;
    try {
        fn();
    } catch (const Ex&) {
        caught = true;
    }
    if (!caught) {
        std::cerr << "FAIL at line " << line << ": expected exception was not thrown\n";
        std::exit(1);
    }
}

#define ASSERT_INVALID(expr) assert_throws<std::invalid_argument>([&] { (void)(expr); }, __LINE__)
#define ASSERT_RUNTIME(expr) assert_throws<std::runtime_error>([&] { (void)(expr); }, __LINE__)

std::string valid_runtime_json(const std::string& spacing = "leading",
                               const std::string& pred = "epsilon", int num_train = 10,
                               int steps_offset = 0, bool set_alpha_one = true,
                               bool clip_sample = false, double vae_scale = 0.18215) {
    std::ostringstream oss;
    oss << R"({"image_size":64,"latent_size":8,"latent_channels":4,"num_classes":1000,)"
        << R"("vae_scaling_factor":)" << vae_scale << R"(,)"
        << R"("label_to_id":{"tench":0,"Tinca tinca":0,"goldfish":1,"white shark":2,"volcano":980},)"
        << R"("scheduler":{"num_train_timesteps":)" << num_train << R"(,"clip_sample":)"
        << (clip_sample ? "true" : "false") << R"(,"clip_sample_range":1.0,"set_alpha_to_one":)"
        << (set_alpha_one ? "true" : "false") << R"(,"steps_offset":)" << steps_offset
        << R"(,"prediction_type":")" << pred << R"(","timestep_spacing":")" << spacing
        << R"(","alphas_cumprod":[)";
    for (int i = 0; i < num_train; ++i) {
        if (i > 0)
            oss << ',';
        const double alpha = 0.99 - 0.08 * static_cast<double>(i);
        oss << alpha;
    }
    oss << "]}}";
    return oss.str();
}

class FakeModule final : public trtmc::ITrtModule {
  public:
    FakeModule(std::vector<trtmc::TensorInfo> ins, std::vector<trtmc::TensorInfo> outs,
               std::vector<float> out_values, std::vector<std::int64_t> actual_out_shape = {},
               std::vector<std::int32_t>* recorded_timesteps = nullptr,
               int* forward_count = nullptr)
        : ins_(std::move(ins)), outs_(std::move(outs)), out_values_(std::move(out_values)),
          actual_out_shape_(std::move(actual_out_shape)), recorded_timesteps_(recorded_timesteps),
          forward_count_(forward_count) {}

    trtmc::TensorMap forward(const trtmc::TensorMap& inputs) override {
        if (forward_count_ != nullptr)
            ++(*forward_count_);
        if (recorded_timesteps_ != nullptr) {
            const auto ts_it = inputs.find("timestep");
            if (ts_it != inputs.end() && ts_it->second.data != nullptr)
                recorded_timesteps_->push_back(
                    *static_cast<const std::int32_t*>(ts_it->second.data));
        }
        trtmc::TensorMap res;
        if (!outs_.empty()) {
            const auto& o = outs_.front();
            res[o.name] = {out_values_.data(),
                           actual_out_shape_.empty() ? o.shape : actual_out_shape_, o.dtype};
        }
        return res;
    }
    trtmc::DeviceTensorMap forward_device(const trtmc::DeviceTensorMap&) override { return {}; }
    void forward_device_async(const trtmc::DeviceTensorMap&) override {}
    void forward_async(const trtmc::TensorMap&) override {}
    void sync() override {}
    cudaStream_t stream() const override { return nullptr; }
    void enable_cuda_graph() override {}
    bool cuda_graph_active() const override { return false; }
    bool cuda_graph_captured() const override { return false; }
    std::int32_t profile_idx() const override { return 0; }
    std::vector<trtmc::TensorInfo> input_info() const override { return ins_; }
    std::vector<trtmc::TensorInfo> output_info() const override { return outs_; }
    bool has_input(const std::string& name) const override {
        for (const auto& t : ins_)
            if (t.name == name)
                return true;
        return false;
    }
    bool has_output(const std::string& name) const override {
        for (const auto& t : outs_)
            if (t.name == name)
                return true;
        return false;
    }
    trtmc::DType tensor_dtype(const std::string& name) const override {
        for (const auto& t : ins_)
            if (t.name == name)
                return t.dtype;
        for (const auto& t : outs_)
            if (t.name == name)
                return t.dtype;
        return trtmc::DType::kFloat32;
    }
    std::vector<std::int64_t> tensor_shape(const std::string& name) const override {
        for (const auto& t : ins_)
            if (t.name == name)
                return t.shape;
        for (const auto& t : outs_)
            if (t.name == name)
                return t.shape;
        return {};
    }
    std::vector<std::int64_t> input_profile_shape(const std::string& name, std::int32_t,
                                                  trtmc::ProfileShapeSelector) const override {
        return tensor_shape(name);
    }
    std::int32_t optimization_profile_count() const override { return 1; }
    void* device_ptr(const std::string&) const override { return nullptr; }
    void bind_external(const std::string&, void*) override {}
    void bind_external(const std::string&, void*, const std::vector<std::int64_t>&) override {}
    std::int32_t input_rank(const std::string& name) const override {
        return static_cast<std::int32_t>(tensor_shape(name).size());
    }
    bool input_is_dynamic(const std::string&) const override { return false; }
    void reset_execution_context() override {}
    void set_timing_label(std::string) override {}
    bool ok() const override { return true; }
    void keep_alive(std::shared_ptr<void>) override {}

  private:
    std::vector<trtmc::TensorInfo> ins_;
    std::vector<trtmc::TensorInfo> outs_;
    std::vector<float> out_values_;
    std::vector<std::int64_t> actual_out_shape_;
    std::vector<std::int32_t>* recorded_timesteps_{nullptr};
    int* forward_count_{nullptr};
};

void test_runtime_json_validation() {
    const auto text = valid_runtime_json();
    const auto meta = trtmc::dit::parse_runtime_metadata(text.data(), text.size());
    ASSERT_TRUE(meta.image_size == 64);
    ASSERT_TRUE(meta.latent_size == 8);
    ASSERT_TRUE(meta.latent_channels == 4);
    ASSERT_TRUE(meta.num_classes == 1000);
    ASSERT_TRUE(meta.latent_element_count() == 256U);
    ASSERT_TRUE(meta.image_pixel_count() == 4096U);

    // Reject raw NUL inside iterator range.
    std::string with_nul = text;
    with_nul.push_back('\0');
    ASSERT_INVALID(trtmc::dit::parse_runtime_metadata(with_nul.data(), with_nul.size()));

    // Reject duplicate keys in an otherwise complete valid JSON object.
    std::string dup = text;
    const auto pos = dup.find("\"latent_size\":8");
    ASSERT_TRUE(pos != std::string::npos);
    dup.replace(pos, 15, "\"latent_size\":8,\"latent_size\":8");
    ASSERT_INVALID(trtmc::dit::parse_runtime_metadata(dup.data(), dup.size()));

    // Reject float masquerading as integer (8.5 must not truncate to 8).
    std::string float_int = text;
    float_int.replace(pos, 15, "\"latent_size\":8.5");
    ASSERT_INVALID(trtmc::dit::parse_runtime_metadata(float_int.data(), float_int.size()));

    // Reject non-power-of-two image/latent ratio (e.g. 96 / 32 = 3) and > 1024 image_size.
    std::string bad_ratio = text;
    bad_ratio.replace(bad_ratio.find("\"image_size\":64"), 15, "\"image_size\":24");
    ASSERT_INVALID(trtmc::dit::parse_runtime_metadata(bad_ratio.data(), bad_ratio.size()));

    std::string huge_img = text;
    huge_img.replace(huge_img.find("\"image_size\":64"), 15, "\"image_size\":2048");
    ASSERT_INVALID(trtmc::dit::parse_runtime_metadata(huge_img.data(), huge_img.size()));
    std::string wrap_int = text;
    wrap_int.replace(pos, 15, "\"latent_size\":4294967304");
    ASSERT_INVALID(trtmc::dit::parse_runtime_metadata(wrap_int.data(), wrap_int.size()));

    // Reject unsupported timestep_spacing, conflicting numeric aliases, zero alphas under
    // v_prediction, and increasing alphas_cumprod schedules.
    const auto bad_spacing = valid_runtime_json("trailing");
    ASSERT_INVALID(trtmc::dit::parse_runtime_metadata(bad_spacing.data(), bad_spacing.size()));

    std::string bad_num_alias = text;
    const auto alias_pos = bad_num_alias.find("\"goldfish\":1");
    ASSERT_TRUE(alias_pos != std::string::npos);
    bad_num_alias.replace(alias_pos, 12, "\"goldfish\":1,\"5\":1");
    ASSERT_INVALID(trtmc::dit::parse_runtime_metadata(bad_num_alias.data(), bad_num_alias.size()));

    std::string escaped_nul_alias = text;
    escaped_nul_alias.replace(alias_pos, 12, "\"gold\\u0000fish\":1");
    ASSERT_INVALID(
        trtmc::dit::parse_runtime_metadata(escaped_nul_alias.data(), escaped_nul_alias.size()));

    std::string zero_vpred = valid_runtime_json("leading", "v_prediction");
    const auto last_alpha = zero_vpred.find("0.27]}");
    ASSERT_TRUE(last_alpha != std::string::npos);
    zero_vpred.replace(last_alpha, 6, "0.0]}");
    ASSERT_INVALID(trtmc::dit::parse_runtime_metadata(zero_vpred.data(), zero_vpred.size()));

    std::string subnormal_alpha = text;
    const auto sub_pos = subnormal_alpha.find("0.27]}");
    ASSERT_TRUE(sub_pos != std::string::npos);
    subnormal_alpha.replace(sub_pos, 6, "1e-42]}");
    ASSERT_INVALID(
        trtmc::dit::parse_runtime_metadata(subnormal_alpha.data(), subnormal_alpha.size()));

    std::string inc_alphas = text;
    const auto inc_pos = inc_alphas.find("0.99,0.91");
    ASSERT_TRUE(inc_pos != std::string::npos);
    inc_alphas.replace(inc_pos, 9, "0.85,0.91");
    ASSERT_INVALID(trtmc::dit::parse_runtime_metadata(inc_alphas.data(), inc_alphas.size()));

    for (const char* bad_clip : {"1e100", "1e-50"}) {
        std::string bad_clip_json = text;
        const auto cpos = bad_clip_json.find("\"clip_sample_range\":1.0");
        ASSERT_TRUE(cpos != std::string::npos);
        bad_clip_json.replace(cpos, 23, std::string("\"clip_sample_range\":") + bad_clip);
        ASSERT_INVALID(
            trtmc::dit::parse_runtime_metadata(bad_clip_json.data(), bad_clip_json.size()));
    }

    // Reject tiny vae_scaling_factor whose FP32 reciprocal overflows float32 under every rounding
    // mode.
    const int saved_round = std::fegetround();
    for (int mode : {FE_TONEAREST, FE_DOWNWARD, FE_UPWARD, FE_TOWARDZERO}) {
        std::fesetround(mode);
        const auto bad_vae_scale =
            valid_runtime_json("leading", "epsilon", 10, 0, true, false, 1e-40);
        ASSERT_INVALID(
            trtmc::dit::parse_runtime_metadata(bad_vae_scale.data(), bad_vae_scale.size()));
    }
    std::fesetround(saved_round);
}

void test_class_resolution() {
    const auto text = valid_runtime_json();
    const auto meta = trtmc::dit::parse_runtime_metadata(text.data(), text.size());

    ASSERT_TRUE(trtmc::dit::resolve_class_id(meta, "tench", std::nullopt) == 0);
    ASSERT_TRUE(trtmc::dit::resolve_class_id(meta, "Tinca tinca", std::nullopt) == 0);
    ASSERT_TRUE(trtmc::dit::resolve_class_id(meta, "volcano", std::nullopt) == 980);
    ASSERT_TRUE(trtmc::dit::resolve_class_id(meta, "0", std::nullopt) == 0);
    ASSERT_TRUE(trtmc::dit::resolve_class_id(meta, "999", std::nullopt) == 999);
    ASSERT_TRUE(trtmc::dit::resolve_class_id(meta, "", std::int64_t{1}) == 1);
    ASSERT_TRUE(trtmc::dit::resolve_class_id(meta, "goldfish", std::int64_t{1}) == 1);

    ASSERT_INVALID(trtmc::dit::resolve_class_id(meta, "00", std::nullopt));
    ASSERT_INVALID(trtmc::dit::resolve_class_id(meta, "+1", std::nullopt));
    ASSERT_INVALID(trtmc::dit::resolve_class_id(meta, " 1", std::nullopt));
    ASSERT_INVALID(trtmc::dit::resolve_class_id(meta, "1000", std::nullopt));
    ASSERT_INVALID(trtmc::dit::resolve_class_id(meta, "a photo of a shark", std::nullopt));
    ASSERT_INVALID(trtmc::dit::resolve_class_id(meta, "", std::nullopt));
    ASSERT_INVALID(trtmc::dit::resolve_class_id(meta, "", std::int64_t{-1}));
    ASSERT_INVALID(trtmc::dit::resolve_class_id(meta, "", std::int64_t{1000}));
    ASSERT_INVALID(trtmc::dit::resolve_class_id(meta, "goldfish", std::int64_t{2}));
    const std::string nul_prompt("tench\0extra", 11);
    ASSERT_INVALID(trtmc::dit::resolve_class_id(meta, nul_prompt, std::nullopt));
}

void test_ddim_schedules_and_narrowing_overflow() {
    trtmc::dit::SchedulerParams sched;
    sched.num_train_timesteps = 1000;
    sched.clip_sample = false;
    sched.set_alpha_to_one = true;
    sched.steps_offset = 0;
    sched.prediction_type = trtmc::dit::PredictionType::Epsilon;
    sched.timestep_spacing = trtmc::dit::TimestepSpacing::Leading;
    sched.alphas_cumprod.resize(1000);
    double prod = 1.0;
    for (int i = 0; i < 1000; ++i) {
        const double beta = 0.0001 + (0.02 - 0.0001) * (static_cast<double>(i) / 999.0);
        prod *= (1.0 - beta);
        sched.alphas_cumprod[static_cast<std::size_t>(i)] = prod;
    }

    const int saved_round = std::fegetround();
    for (int mode : {FE_TONEAREST, FE_DOWNWARD, FE_UPWARD, FE_TOWARDZERO}) {
        std::fesetround(mode);
        const auto ts25 = trtmc::dit::build_ddim_timesteps(sched, 25);
        ASSERT_TRUE(ts25.size() == 25U);
        ASSERT_TRUE(ts25.front() == 960);
        ASSERT_TRUE(ts25.back() == 0);
        for (std::size_t i = 0; i < ts25.size(); ++i)
            ASSERT_TRUE(ts25[i] == static_cast<std::int32_t>((24 - i) * 40));
    }
    std::fesetround(saved_round);

    ASSERT_INVALID(trtmc::dit::build_ddim_timesteps(sched, 0));
    ASSERT_INVALID(trtmc::dit::build_ddim_timesteps(sched, 1001));

    auto bad_offset = sched;
    bad_offset.steps_offset = 50;
    ASSERT_INVALID(trtmc::dit::build_ddim_timesteps(bad_offset, 25));

    // Analytical DDIM epsilon step check at final step t=0.
    std::vector<float> sample{1.25F, -0.75F};
    const std::vector<float> eps{0.5F, -0.25F};
    const double a0 = sched.alphas_cumprod[0];
    const double expected0 = (1.25 - std::sqrt(1.0 - a0) * 0.5) / std::sqrt(a0);
    const double expected1 = (-0.75 - std::sqrt(1.0 - a0) * (-0.25)) / std::sqrt(a0);
    trtmc::dit::apply_ddim_step(sched, 25, 0, eps, sample);
    ASSERT_TRUE(std::fabs(static_cast<double>(sample[0]) - expected0) < 1e-6);
    ASSERT_TRUE(std::fabs(static_cast<double>(sample[1]) - expected1) < 1e-6);

    // Narrowing float32 overflow check at final step: sample = FLT_MAX, alpha = 0.25, eps = 0
    // produces finite double 2 * FLT_MAX, which must throw instead of storing +Inf.
    auto overflow_sched = sched;
    overflow_sched.alphas_cumprod[0] = 0.25;
    std::vector<float> huge_sample{std::numeric_limits<float>::max()};
    const std::vector<float> zero_eps{0.0F};
    ASSERT_RUNTIME(trtmc::dit::apply_ddim_step(overflow_sched, 25, 0, zero_eps, huge_sample));

    // CFG float32 overflow check: uncond = -FLT_MAX, cond = FLT_MAX, scale = 4.0 must throw.
    ASSERT_TRUE(std::fabs(trtmc::dit::apply_cfg(1.0F, 3.0F, 4.0) - 9.0F) < 1e-6F);
    ASSERT_RUNTIME(trtmc::dit::apply_cfg(-std::numeric_limits<float>::max(),
                                         std::numeric_limits<float>::max(), 4.0));
}

void test_pipeline_binding_and_vae_scale_guards() {
    const auto text = valid_runtime_json();
    const auto meta = trtmc::dit::parse_runtime_metadata(text.data(), text.size());

    const std::vector<trtmc::TensorInfo> valid_t_in{
        {"latents", {1, 4, 8, 8}, trtmc::DType::kFloat32, true},
        {"timestep", {1}, trtmc::DType::kInt32, true},
        {"class_labels", {1}, trtmc::DType::kInt32, true},
    };
    const std::vector<trtmc::TensorInfo> valid_t_out{
        {"epsilon", {1, 4, 8, 8}, trtmc::DType::kFloat32, false},
    };
    const std::vector<trtmc::TensorInfo> valid_v_in{
        {"latents", {1, 4, 8, 8}, trtmc::DType::kFloat32, true},
    };
    const std::vector<trtmc::TensorInfo> valid_v_out{
        {"image", {1, 3, 64, 64}, trtmc::DType::kFloat32, false},
    };

    // Extra unexpected input binding on transformer.plan must fail at load.
    auto extra_t_in = valid_t_in;
    extra_t_in.push_back({"extra_cond", {1, 8}, trtmc::DType::kFloat32, true});
    ASSERT_INVALID(trtmc::dit::Pipeline(meta, [&](const std::string& name) {
        if (name == "transformer.plan")
            return std::make_unique<FakeModule>(extra_t_in, valid_t_out,
                                                std::vector<float>(256, 0.0F));
        return std::make_unique<FakeModule>(valid_v_in, valid_v_out,
                                            std::vector<float>(12288, 0.0F));
    }));

    // Returned tensor shape mismatch with same numel ({1, 12, 32, 32} vs {1, 3, 64, 64}) must fail.
    trtmc::dit::Pipeline bad_shape_pipe(meta, [&](const std::string& name) {
        if (name == "transformer.plan")
            return std::make_unique<FakeModule>(valid_t_in, valid_t_out,
                                                std::vector<float>(256, 0.0F));
        return std::make_unique<FakeModule>(valid_v_in, valid_v_out,
                                            std::vector<float>(12288, 0.0F),
                                            std::vector<std::int64_t>{1, 12, 32, 32});
    });
    const std::array<trtmc::internal::ConfigEntry, 2> cfg_entries{
        trtmc::internal::ConfigEntry{"num_steps", std::int64_t{1}},
        trtmc::internal::ConfigEntry{"guidance_scale", 1.0},
    };
    ASSERT_RUNTIME(bad_shape_pipe.run(
        {"tench", {}}, trtmc::Span<const trtmc::internal::ConfigEntry>{cfg_entries.data(), 2}));

    // Latent division by vae_scaling_factor (0.18215) overflowing float32 must fail before VAE.
    int vae_calls = 0;
    trtmc::dit::Pipeline scale_overflow_pipe(meta, [&](const std::string& name) {
        if (name == "transformer.plan")
            return std::make_unique<FakeModule>(valid_t_in, valid_t_out,
                                                std::vector<float>(256, 0.0F));
        return std::make_unique<FakeModule>(valid_v_in, valid_v_out,
                                            std::vector<float>(12288, 0.0F),
                                            std::vector<std::int64_t>{}, nullptr, &vae_calls);
    });
    std::vector<float> huge_init(256, std::numeric_limits<float>::max() * 0.5F);
    bool caught_scale_overflow = false;
    try {
        (void)scale_overflow_pipe.run(
            {"tench", {huge_init.data(), huge_init.size()}},
            trtmc::Span<const trtmc::internal::ConfigEntry>{cfg_entries.data(), 2});
    } catch (const std::runtime_error& err) {
        caught_scale_overflow =
            std::string(err.what()).find("scaled latent overflowed float32") != std::string::npos;
    }
    ASSERT_TRUE(caught_scale_overflow);
    ASSERT_TRUE(vae_calls == 0);

    // Prompt-only run omitting num_steps succeeds on a 10-timestep bundle with steps_offset=2
    // and executes the exact 8-step leading schedule {9, 8, 7, 6, 5, 4, 3, 2} (2 calls/step under
    // default CFG=4.0).
    const auto offset_json = valid_runtime_json("leading", "epsilon", 10, 2);
    const auto offset_meta =
        trtmc::dit::parse_runtime_metadata(offset_json.data(), offset_json.size());
    std::vector<std::int32_t> seen_timesteps;
    trtmc::dit::Pipeline default_steps_pipe(offset_meta, [&](const std::string& name) {
        if (name == "transformer.plan")
            return std::make_unique<FakeModule>(valid_t_in, valid_t_out,
                                                std::vector<float>(256, 0.0F),
                                                std::vector<std::int64_t>{}, &seen_timesteps);
        return std::make_unique<FakeModule>(valid_v_in, valid_v_out,
                                            std::vector<float>(12288, 0.0F));
    });
    const auto img = default_steps_pipe.run({"tench", {}}, {});
    ASSERT_TRUE(img.height == 64 && img.width == 64 && img.channels == 3 &&
                img.pixels.size() == 12288U);
    const std::vector<std::int32_t> expected_calls{9, 9, 8, 8, 7, 7, 6, 6, 5, 5, 4, 4, 3, 3, 2, 2};
    ASSERT_TRUE(seen_timesteps == expected_calls);
}

} // namespace

int main() {
    test_runtime_json_validation();
    test_class_resolution();
    test_ddim_schedules_and_narrowing_overflow();
    test_pipeline_binding_and_vae_scale_guards();
    std::cout << "dit_host tests passed\n";
    return 0;
}
