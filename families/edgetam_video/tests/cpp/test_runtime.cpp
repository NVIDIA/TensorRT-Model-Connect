/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/edgetam_video/runtime/image_ops.h"
#include "families/edgetam_video/runtime/pipeline.h"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace trtmc;
using namespace trtmc::edgetam_video;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "CHECK FAILED: " << msg << '\n';
        std::exit(1);
    }
}

template <class Exception, class Fn>
void check_throws(Fn&& fn, const char* msg) {
    bool caught = false;
    try {
        fn();
    } catch (const Exception&) {
        caught = true;
    }
    check(caught, msg);
}

struct MockSpec {
    DType dtype{DType::kFloat32};
    std::vector<std::int64_t> shape;
    std::vector<std::int64_t> min_s;
    std::vector<std::int64_t> max_s;
};

class MockEngine final : public ITrtModule {
  public:
    using Handler = std::function<TensorMap(const TensorMap&, std::vector<std::vector<float>>&)>;

    MockEngine(std::map<std::string, MockSpec> inputs, std::map<std::string, MockSpec> outputs,
               Handler handler)
        : inputs_(std::move(inputs)), outputs_(std::move(outputs)), handler_(std::move(handler)) {}

    TensorMap forward(const TensorMap& inputs) override {
        scratch_.clear();
        return handler_(inputs, scratch_);
    }
    DeviceTensorMap forward_device(const DeviceTensorMap&) override { return {}; }
    void forward_device_async(const DeviceTensorMap&) override {}
    void forward_async(const TensorMap&) override {}
    void sync() override {}
    cudaStream_t stream() const override { return nullptr; }
    void enable_cuda_graph() override {}
    bool cuda_graph_active() const override { return false; }
    bool cuda_graph_captured() const override { return false; }
    int32_t profile_idx() const override { return 0; }
    std::vector<TensorInfo> input_info() const override {
        std::vector<TensorInfo> out;
        for (const auto& [name, sp] : inputs_)
            out.push_back({name, sp.shape, sp.dtype});
        return out;
    }
    std::vector<TensorInfo> output_info() const override {
        std::vector<TensorInfo> out;
        for (const auto& [name, sp] : outputs_)
            out.push_back({name, sp.shape, sp.dtype});
        return out;
    }
    bool has_input(const std::string& name) const override {
        return inputs_.find(name) != inputs_.end();
    }
    bool has_output(const std::string& name) const override {
        return outputs_.find(name) != outputs_.end();
    }
    DType tensor_dtype(const std::string& name) const override {
        const auto i = inputs_.find(name);
        if (i != inputs_.end())
            return i->second.dtype;
        return outputs_.at(name).dtype;
    }
    std::vector<int64_t> tensor_shape(const std::string& name) const override {
        const auto i = inputs_.find(name);
        if (i != inputs_.end())
            return i->second.shape;
        return outputs_.at(name).shape;
    }
    std::vector<int64_t> input_profile_shape(const std::string& name, int32_t,
                                             ProfileShapeSelector sel) const override {
        const auto& sp = inputs_.at(name);
        return sel == ProfileShapeSelector::kMin ? sp.min_s : sp.max_s;
    }
    int32_t optimization_profile_count() const override { return 1; }
    void* device_ptr(const std::string&) const override { return nullptr; }
    void bind_external(const std::string&, void*) override {}
    void bind_external(const std::string&, void*, const std::vector<int64_t>&) override {}
    int32_t input_rank(const std::string& name) const override {
        return static_cast<int32_t>(inputs_.at(name).shape.size());
    }
    bool input_is_dynamic(const std::string&) const override { return true; }
    void reset_execution_context() override {}
    void set_timing_label(std::string) override {}
    bool ok() const override { return true; }
    void keep_alive(std::shared_ptr<void>) override {}

  private:
    std::map<std::string, MockSpec> inputs_;
    std::map<std::string, MockSpec> outputs_;
    Handler handler_;
    std::vector<std::vector<float>> scratch_;
};

std::pair<nlohmann::json, std::vector<char>> valid_bundle_meta(bool with_tpos = false) {
    const int hd = 32;
    const int md = 16;
    const int nmem = 3;
    const int sm_tok = 8;
    std::vector<float> floats;
    nlohmann::json offsets = nlohmann::json::object();
    auto push = [&](const char* name, std::size_t n, float val) {
        const std::size_t off = floats.size() * sizeof(float);
        floats.insert(floats.end(), n, val);
        offsets[name] = {off, n * sizeof(float)};
    };
    push("no_memory_embedding", hd, 0.25F);
    push("no_object_pointer", hd, -0.5F);
    push("memory_temporal_positional_encoding", nmem * md, 0.1F);
    push("maskmem_pos_enc", sm_tok * md, 0.05F);
    push("mask_downsample_weight", 16U, 0.0625F);
    push("mask_downsample_bias", 1U, 0.0F);
    if (with_tpos) {
        push("temporal_pe_proj_weight", md * hd, 0.01F);
        push("temporal_pe_proj_bias", md, 0.02F);
    }

    std::vector<char> blob(floats.size() * sizeof(float));
    std::memcpy(blob.data(), floats.data(), blob.size());

    nlohmann::json j = {
        {"primary_task", "frames_points_to_mask_tracks"},
        {"precision", "fp32"},
        {"image_size", 64},
        {"low_res_mask_size", 16},
        {"feature_height", 4},
        {"feature_width", 4},
        {"hidden_dim", hd},
        {"mem_dim", md},
        {"num_mask_tokens", 4},
        {"num_maskmem", nmem},
        {"spatial_memory_tokens_per_frame", sm_tok},
        {"max_points_per_prompt", 8},
        {"max_spatial_memory_frames", 8},
        {"max_object_pointer_tokens", 32},
        {"max_object_pointers_in_encoder", 4},
        {"max_cond_frame_num", -1},
        {"multimask_output_in_sam", true},
        {"multimask_min_pt_num", 0},
        {"multimask_max_pt_num", 1},
        {"multimask_output_for_tracking", true},
        {"dynamic_multimask_via_stability", true},
        {"dynamic_multimask_stability_delta", 0.05},
        {"dynamic_multimask_stability_thresh", 0.98},
        {"enable_temporal_pos_encoding_for_object_pointers", with_tpos},
        {"rescale_factor", 1.0 / 255.0},
        {"image_mean", {0.485, 0.456, 0.406}},
        {"image_std", {0.229, 0.224, 0.225}},
        {"constants_byte_length", static_cast<int>(blob.size())},
        {"constants", offsets},
    };
    return {j, blob};
}

EngineSuite make_mock_suite(const RuntimeMetadata& m) {
    const std::int64_t img = m.preprocess.image_size;
    const std::int64_t low = m.low_res_mask_size;
    const std::int64_t fh = m.feature_height;
    const std::int64_t fw = m.feature_width;
    const std::int64_t hd = m.hidden_dim;
    const std::int64_t md = m.mem_dim;
    const std::int64_t mt = m.num_mask_tokens;
    const std::int64_t sm_tok = m.spatial_memory_tokens_per_frame;

    EngineSuite suite;
    suite.vision_encoder = std::make_unique<MockEngine>(
        std::map<std::string, MockSpec>{
            {"pixel_values", {DType::kFloat32, {1, 3, img, img}, {}, {}}},
        },
        std::map<std::string, MockSpec>{
            {"feat_s0", {DType::kFloat32, {1, hd / 8, low, low}, {}, {}}},
            {"feat_s1", {DType::kFloat32, {1, hd / 4, fh * 2, fw * 2}, {}, {}}},
            {"vision_feats", {DType::kFloat32, {1, hd, fh, fw}, {}, {}}},
        },
        [=](const TensorMap& in, std::vector<std::vector<float>>& buf) {
            const float marker = static_cast<const float*>(in.at("pixel_values").data)[0];
            buf.emplace_back(static_cast<std::size_t>((hd / 8) * low * low), 0.1F);
            buf.emplace_back(static_cast<std::size_t>((hd / 4) * fh * 2 * fw * 2), 0.2F);
            buf.emplace_back(static_cast<std::size_t>(hd * fh * fw), marker * 0.01F + 1.0F);
            return TensorMap{
                {"feat_s0", {buf[0].data(), {1, hd / 8, low, low}, DType::kFloat32}},
                {"feat_s1", {buf[1].data(), {1, hd / 4, fh * 2, fw * 2}, DType::kFloat32}},
                {"vision_feats", {buf[2].data(), {1, hd, fh, fw}, DType::kFloat32}},
            };
        });

    suite.memory_attention = std::make_unique<MockEngine>(
        std::map<std::string, MockSpec>{
            {"vision_feats", {DType::kFloat32, {1, hd, fh, fw}, {}, {}}},
            {"spatial_mem",
             {DType::kFloat32,
              {1, -1, sm_tok, md},
              {1, 1, sm_tok, md},
              {1, m.max_spatial_memory_frames, sm_tok, md}}},
            {"spatial_mem_pos",
             {DType::kFloat32,
              {1, -1, sm_tok, md},
              {1, 1, sm_tok, md},
              {1, m.max_spatial_memory_frames, sm_tok, md}}},
            {"obj_ptr",
             {DType::kFloat32, {1, -1, md}, {1, 1, md}, {1, m.max_object_pointer_tokens, md}}},
            {"obj_ptr_pos",
             {DType::kFloat32, {1, -1, md}, {1, 1, md}, {1, m.max_object_pointer_tokens, md}}},
            {"obj_ptr_mask",
             {DType::kFloat32,
              {1, 1, 1, -1},
              {1, 1, 1, 1},
              {1, 1, 1, m.max_object_pointer_tokens}}},
        },
        std::map<std::string, MockSpec>{
            {"conditioned_feats", {DType::kFloat32, {1, hd, fh, fw}, {}, {}}},
        },
        [=](const TensorMap& in, std::vector<std::vector<float>>& buf) {
            const float vf0 = static_cast<const float*>(in.at("vision_feats").data)[0];
            const float sm0 = static_cast<const float*>(in.at("spatial_mem").data)[0];
            buf.emplace_back(static_cast<std::size_t>(hd * fh * fw), vf0 + 0.5F * sm0);
            return TensorMap{
                {"conditioned_feats", {buf[0].data(), {1, hd, fh, fw}, DType::kFloat32}},
            };
        });

    suite.mask_decoder = std::make_unique<MockEngine>(
        std::map<std::string, MockSpec>{
            {"image_embeddings", {DType::kFloat32, {1, hd, fh, fw}, {}, {}}},
            {"feat_s0", {DType::kFloat32, {1, hd / 8, low, low}, {}, {}}},
            {"feat_s1", {DType::kFloat32, {1, hd / 4, fh * 2, fw * 2}, {}, {}}},
            {"point_coords",
             {DType::kFloat32, {1, 1, -1, 2}, {1, 1, 1, 2}, {1, 1, m.max_points_per_prompt, 2}}},
            {"point_labels",
             {DType::kInt32, {1, 1, -1}, {1, 1, 1}, {1, 1, m.max_points_per_prompt}}},
            {"mask_input", {DType::kFloat32, {1, 1, low, low}, {}, {}}},
            {"has_mask_input", {DType::kFloat32, {1, 1, 1, 1}, {}, {}}},
        },
        std::map<std::string, MockSpec>{
            {"all_masks", {DType::kFloat32, {1, mt, low, low}, {}, {}}},
            {"all_iou_scores", {DType::kFloat32, {1, mt}, {}, {}}},
            {"all_obj_pointers", {DType::kFloat32, {1, mt, hd}, {}, {}}},
            {"object_score_logits", {DType::kFloat32, {1, 1}, {}, {}}},
        },
        [=](const TensorMap& in, std::vector<std::vector<float>>& buf) {
            const float ie0 = static_cast<const float*>(in.at("image_embeddings").data)[0];
            const auto npts = static_cast<float>(in.at("point_labels").shape[2]);
            const auto lbl0 = static_cast<const std::int32_t*>(in.at("point_labels").data)[0];
            buf.emplace_back(static_cast<std::size_t>(mt * low * low),
                             lbl0 == 0 ? -2.0F : (ie0 + npts));
            buf.push_back({0.5F, 0.7F, 0.9F, 0.6F});
            buf.emplace_back(static_cast<std::size_t>(mt * hd), 0.3F * npts);
            buf.push_back({2.5F});
            return TensorMap{
                {"all_masks", {buf[0].data(), {1, mt, low, low}, DType::kFloat32}},
                {"all_iou_scores", {buf[1].data(), {1, mt}, DType::kFloat32}},
                {"all_obj_pointers", {buf[2].data(), {1, mt, hd}, DType::kFloat32}},
                {"object_score_logits", {buf[3].data(), {1, 1}, DType::kFloat32}},
            };
        });

    suite.memory_encoder = std::make_unique<MockEngine>(
        std::map<std::string, MockSpec>{
            {"vision_feats", {DType::kFloat32, {1, hd, fh, fw}, {}, {}}},
            {"pred_masks_high_res", {DType::kFloat32, {1, 1, img, img}, {}, {}}},
            {"is_mask_from_pts", {DType::kFloat32, {1, 1, 1, 1}, {}, {}}},
            {"is_obj_appearing", {DType::kFloat32, {1, 1, 1, 1}, {}, {}}},
        },
        std::map<std::string, MockSpec>{
            {"maskmem_features", {DType::kFloat32, {1, sm_tok, md}, {}, {}}},
        },
        [=](const TensorMap& in, std::vector<std::vector<float>>& buf) {
            const float hr0 = static_cast<const float*>(in.at("pred_masks_high_res").data)[0];
            buf.emplace_back(static_cast<std::size_t>(sm_tok * md), hr0 * 0.1F);
            return TensorMap{
                {"maskmem_features", {buf[0].data(), {1, sm_tok, md}, DType::kFloat32}},
            };
        });
    return suite;
}

std::vector<char> to_chars(const std::string& s) {
    return {s.begin(), s.end()};
}

void test_metadata_validation() {
    auto [j, blob] = valid_bundle_meta(true);
    const auto parsed = parse_bundle_metadata(to_chars(j.dump()), blob);
    check(parsed.metadata.preprocess.image_size == 64, "parsed image_size");

    // Reject raw NUL
    auto with_nul = to_chars(j.dump());
    with_nul.push_back('\0');
    check_throws<std::runtime_error>([&] { parse_bundle_metadata(with_nul, blob); },
                                     "reject raw NUL");

    // Reject duplicate keys in otherwise complete valid metadata
    std::string dup = j.dump();
    dup.replace(dup.size() - 1U, 1U, ",\"precision\":\"fp32\"}");
    bool threw_dup = false;
    try {
        (void)parse_bundle_metadata(to_chars(dup), blob);
    } catch (const std::runtime_error& err) {
        threw_dup = std::string(err.what()).find("repeats key") != std::string::npos;
    }
    check(threw_dup, "reject duplicate keys with specific diagnostic");

    // Reject float coercion to int32
    auto float_int = j;
    float_int["image_size"] = 64.5;
    check_throws<std::runtime_error>(
        [&] { parse_bundle_metadata(to_chars(float_int.dump()), blob); }, "reject float for int32");

    // Reject boolean coercion to int32
    auto bool_int = j;
    bool_int["num_maskmem"] = true;
    check_throws<std::runtime_error>(
        [&] { parse_bundle_metadata(to_chars(bool_int.dump()), blob); }, "reject bool for int32");

    // Reject infinite std
    PreprocessConfig bad_cfg;
    bad_cfg.std = {std::numeric_limits<float>::infinity(), 0.224F, 0.225F};
    check(!normalization_is_finite(bad_cfg), "reject infinite std");
}

void test_tracking_lifecycle() {
    auto [j, blob] = valid_bundle_meta(true);
    auto parsed = parse_bundle_metadata(to_chars(j.dump()), blob);
    EdgeTamVideoRuntime runtime(make_mock_suite(parsed.metadata), parsed.metadata,
                                parsed.constants);

    const std::uint32_t h = 8, w = 12;
    std::vector<std::uint8_t> f0(h * w * 3U, 64U);
    std::vector<std::uint8_t> f1(h * w * 3U, 128U);
    std::vector<std::uint8_t> f2(h * w * 3U, 192U);
    std::vector<internal::ImageView> views{
        {f0.data(), f0.size(), h, w, 3, internal::ImageFormat::UInt8},
        {f1.data(), f1.size(), h, w, 3, internal::ImageFormat::UInt8},
        {f2.data(), f2.size(), h, w, 3, internal::ImageFormat::UInt8},
    };
    internal::VideoView clip{{views.data(), views.size()}, {}};

    // Object ID 0 is a valid identifier, not unset.
    const internal::PointPrompt p_fg{{4.0F, 3.0F}, true};
    const internal::PointPrompt p_bg{{1.0F, 1.0F}, false};
    auto start =
        runtime.create_points_tracks(clip, {1, 0, {&p_fg, 1}, internal::PointUpdate::Replace}, {});
    check(start.prompted_frame.metadata.frame_index == 1 &&
              start.prompted_frame.metadata.object_ids == std::vector<std::int64_t>{0},
          "object_id 0 preserved on prompt frame 1");

    // Forward propagation from frame 0 when conditioning frame is at frame 1 exercises P == 0
    // (no eligible conditioning pointers <= frame 0).
    auto prop_p0 =
        start.session->start_propagation({0, 3, internal::PropagationDirection::Forward});
    auto r0 = prop_p0->next();
    auto r1 = prop_p0->next();
    auto r2 = prop_p0->next();
    check(r0.has_value() && r0->metadata.frame_index == 0, "P==0 frame 0 tracked");
    check(r1.has_value() && r1->metadata.frame_index == 1, "frame 1 cached cond");
    check(r2.has_value() && r2->metadata.frame_index == 2 && !prop_p0->next().has_value(),
          "frame 2 tracked and END");

    // Append overflow must not mutate stored points
    std::vector<internal::PointPrompt> too_many(8, p_fg);
    auto* pt_ed = start.session->points();
    check_throws<std::invalid_argument>(
        [&] {
            pt_ed->update_points(
                {1, 0, {too_many.data(), too_many.size()}, internal::PointUpdate::Append}, {});
        },
        "reject append exceeding max_points_per_prompt");

    // Valid append works and changes output
    const auto appended =
        pt_ed->update_points({1, 0, {&p_bg, 1}, internal::PointUpdate::Append}, {});
    check(std::get<std::vector<float>>(appended.masks).size() == h * w, "append succeeded");

    // Add second object via box editor + backward propagation
    const auto boxed =
        start.session->boxes()->update_box({2, -7, {1.0F, 1.0F, 6.0F, 5.0F}, {}}, {});
    check((boxed.metadata.object_ids == std::vector<std::int64_t>{0, -7}),
          "negative object_id added in order");

    auto prop_back =
        start.session->start_propagation({2, 2, internal::PropagationDirection::Backward});
    auto b2 = prop_back->next();
    prop_back->cancel();
    check(b2.has_value() && b2->metadata.frame_index == 2 && !prop_back->next().has_value(),
          "backward propagation and cancel");

    // Mask editor & remove_object & reset
    std::vector<std::uint8_t> bin_mask(h * w, 1U);
    const auto masked = start.session->masks()->update_mask(
        {0, -7, {{bin_mask.data(), bin_mask.size()}, h, w}}, {});
    check(masked.metadata.object_ids.size() == 2U, "mask update keeps two objects");

    const auto rm1 = start.session->objects()->remove_object(0);
    check(rm1.frames[0].metadata.object_ids == std::vector<std::int64_t>{-7} &&
              rm1.frames[0].metadata.removed_object_ids == std::vector<std::int64_t>{0},
          "remove first object");
    const auto rm2 = start.session->objects()->remove_object(-7);
    check(rm2.frames[0].metadata.object_ids.empty() &&
              std::get<std::vector<float>>(rm2.frames[0].masks).empty(),
          "remove last object yields empty masks");

    start.session->resetter()->reset();
    check_throws<std::invalid_argument>(
        [&] { start.session->start_propagation({0, 1, internal::PropagationDirection::Forward}); },
        "propagation rejected after reset");

    // Float32 [0, 1] input preserves sub-byte differences without 8-bit quantization.
    std::vector<float> f0_a(f0.size(), 0.251F);
    std::vector<float> f0_b(f0.size(), 0.252F);
    const auto prep_f32_a = preprocess_frame(
        {f0_a.data(), f0_a.size() * sizeof(float), h, w, 3, internal::ImageFormat::Float32},
        parsed.metadata.preprocess);
    const auto prep_f32_b = preprocess_frame(
        {f0_b.data(), f0_b.size() * sizeof(float), h, w, 3, internal::ImageFormat::Float32},
        parsed.metadata.preprocess);
    check(prep_f32_a != prep_f32_b && std::fabs(prep_f32_b[0] - prep_f32_a[0]) > 1e-3F,
          "Float32 preprocessing preserves sub-byte continuous differences");
}

void test_review_regressions() {
    auto [j, blob] = valid_bundle_meta(false);
    auto parsed = parse_bundle_metadata(to_chars(j.dump()), blob);

    // 1. Extra unexpected engine input is rejected at load.
    {
        auto bad_suite = make_mock_suite(parsed.metadata);
        const std::int64_t img = parsed.metadata.preprocess.image_size;
        const std::int64_t low = parsed.metadata.low_res_mask_size;
        const std::int64_t fh = parsed.metadata.feature_height;
        const std::int64_t fw = parsed.metadata.feature_width;
        const std::int64_t hd = parsed.metadata.hidden_dim;
        bad_suite.vision_encoder = std::make_unique<MockEngine>(
            std::map<std::string, MockSpec>{
                {"pixel_values", {DType::kFloat32, {1, 3, img, img}, {}, {}}},
                {"extra_input", {DType::kFloat32, {1}, {}, {}}},
            },
            std::map<std::string, MockSpec>{
                {"feat_s0", {DType::kFloat32, {1, hd / 8, low, low}, {}, {}}},
                {"feat_s1", {DType::kFloat32, {1, hd / 4, fh * 2, fw * 2}, {}, {}}},
                {"vision_feats", {DType::kFloat32, {1, hd, fh, fw}, {}, {}}},
            },
            [](const TensorMap&, std::vector<std::vector<float>>&) { return TensorMap{}; });
        check_throws<std::runtime_error>(
            [&] {
                EdgeTamVideoRuntime rt(std::move(bad_suite), parsed.metadata, parsed.constants);
            },
            "reject engine with extra input");
    }

    // 2. Single-mask stability fallback selects best_multi mask while keeping token 0 pointer,
    //    corrections on already-tracked frames persist across propagation, and injected failures
    //    leave prompt/cursor state intact for retry.
    std::atomic<bool> fail_mem_enc{false};
    std::atomic<float> last_seen_ptr0{0.0F};
    std::atomic<float> last_seen_ptr_pos0{0.0F};
    std::atomic<float> last_seen_ptr_mask0{0.0F};
    std::atomic<std::int64_t> last_seen_ptr_tokens{0};
    std::mutex seen_pts_mu;
    std::vector<float> last_seen_coords;
    std::vector<std::int32_t> last_seen_labels;
    std::vector<float> last_seen_high_res_mask;
    {
        auto suite = make_mock_suite(parsed.metadata);
        const std::int64_t img = parsed.metadata.preprocess.image_size;
        const std::int64_t low = parsed.metadata.low_res_mask_size;
        const std::int64_t fh = parsed.metadata.feature_height;
        const std::int64_t fw = parsed.metadata.feature_width;
        const std::int64_t hd = parsed.metadata.hidden_dim;
        const std::int64_t md = parsed.metadata.mem_dim;
        const std::int64_t mt = parsed.metadata.num_mask_tokens;
        const std::int64_t sm_tok = parsed.metadata.spatial_memory_tokens_per_frame;

        suite.memory_attention = std::make_unique<MockEngine>(
            std::map<std::string, MockSpec>{
                {"vision_feats", {DType::kFloat32, {1, hd, fh, fw}, {}, {}}},
                {"spatial_mem",
                 {DType::kFloat32,
                  {1, -1, sm_tok, md},
                  {1, 1, sm_tok, md},
                  {1, parsed.metadata.max_spatial_memory_frames, sm_tok, md}}},
                {"spatial_mem_pos",
                 {DType::kFloat32,
                  {1, -1, sm_tok, md},
                  {1, 1, sm_tok, md},
                  {1, parsed.metadata.max_spatial_memory_frames, sm_tok, md}}},
                {"obj_ptr",
                 {DType::kFloat32,
                  {1, -1, md},
                  {1, 1, md},
                  {1, parsed.metadata.max_object_pointer_tokens, md}}},
                {"obj_ptr_pos",
                 {DType::kFloat32,
                  {1, -1, md},
                  {1, 1, md},
                  {1, parsed.metadata.max_object_pointer_tokens, md}}},
                {"obj_ptr_mask",
                 {DType::kFloat32,
                  {1, 1, 1, -1},
                  {1, 1, 1, 1},
                  {1, 1, 1, parsed.metadata.max_object_pointer_tokens}}},
            },
            std::map<std::string, MockSpec>{
                {"conditioned_feats", {DType::kFloat32, {1, hd, fh, fw}, {}, {}}},
            },
            [=, &last_seen_ptr0, &last_seen_ptr_pos0, &last_seen_ptr_mask0,
             &last_seen_ptr_tokens](const TensorMap& in, std::vector<std::vector<float>>& buf) {
                const float vf0 = static_cast<const float*>(in.at("vision_feats").data)[0];
                last_seen_ptr0.store(static_cast<const float*>(in.at("obj_ptr").data)[0]);
                last_seen_ptr_pos0.store(static_cast<const float*>(in.at("obj_ptr_pos").data)[0]);
                last_seen_ptr_mask0.store(static_cast<const float*>(in.at("obj_ptr_mask").data)[0]);
                last_seen_ptr_tokens.store(in.at("obj_ptr").shape[1]);
                buf.emplace_back(static_cast<std::size_t>(hd * fh * fw), vf0);
                return TensorMap{
                    {"conditioned_feats", {buf[0].data(), {1, hd, fh, fw}, DType::kFloat32}},
                };
            });

        suite.mask_decoder = std::make_unique<MockEngine>(
            std::map<std::string, MockSpec>{
                {"image_embeddings", {DType::kFloat32, {1, hd, fh, fw}, {}, {}}},
                {"feat_s0", {DType::kFloat32, {1, hd / 8, low, low}, {}, {}}},
                {"feat_s1", {DType::kFloat32, {1, hd / 4, fh * 2, fw * 2}, {}, {}}},
                {"point_coords",
                 {DType::kFloat32,
                  {1, 1, -1, 2},
                  {1, 1, 1, 2},
                  {1, 1, parsed.metadata.max_points_per_prompt, 2}}},
                {"point_labels",
                 {DType::kInt32,
                  {1, 1, -1},
                  {1, 1, 1},
                  {1, 1, parsed.metadata.max_points_per_prompt}}},
                {"mask_input", {DType::kFloat32, {1, 1, low, low}, {}, {}}},
                {"has_mask_input", {DType::kFloat32, {1, 1, 1, 1}, {}, {}}},
            },
            std::map<std::string, MockSpec>{
                {"all_masks", {DType::kFloat32, {1, mt, low, low}, {}, {}}},
                {"all_iou_scores", {DType::kFloat32, {1, mt}, {}, {}}},
                {"all_obj_pointers", {DType::kFloat32, {1, mt, hd}, {}, {}}},
                {"object_score_logits", {DType::kFloat32, {1, 1}, {}, {}}},
            },
            [=, &seen_pts_mu, &last_seen_coords,
             &last_seen_labels](const TensorMap& in, std::vector<std::vector<float>>& buf) {
                const auto npts = static_cast<std::size_t>(in.at("point_labels").shape[2]);
                const auto* pc = static_cast<const float*>(in.at("point_coords").data);
                const auto* pl = static_cast<const std::int32_t*>(in.at("point_labels").data);
                {
                    const std::lock_guard<std::mutex> g(seen_pts_mu);
                    last_seen_coords.assign(pc, pc + npts * 2U);
                    last_seen_labels.assign(pl, pl + npts);
                }
                const auto lbl0 = pl[0];
                const float ie0 = static_cast<const float*>(in.at("image_embeddings").data)[0];
                const std::size_t area = static_cast<std::size_t>(low * low);
                std::vector<float> masks(static_cast<std::size_t>(mt) * area, 0.0F);
                // Token 0 mask sits at +0.02 (between -0.05 and +0.05 -> stability 0.0 < 0.98).
                std::fill(masks.begin(), masks.begin() + static_cast<std::ptrdiff_t>(area), 0.02F);
                std::fill(masks.begin() + static_cast<std::ptrdiff_t>(2U * area),
                          masks.begin() + static_cast<std::ptrdiff_t>(3U * area),
                          (lbl0 >= 0 ? 7.0F : 3.0F) + (ie0 - 1.25F) * 0.1F);
                buf.push_back(std::move(masks));
                buf.push_back({0.4F, 0.6F, 0.95F, 0.5F});
                std::vector<float> ptrs(static_cast<std::size_t>(mt * hd), 0.0F);
                std::fill(ptrs.begin(), ptrs.begin() + hd, 11.0F);
                std::fill(ptrs.begin() + 2 * hd, ptrs.begin() + 3 * hd, 99.0F);
                buf.push_back(std::move(ptrs));
                buf.push_back({4.0F});
                return TensorMap{
                    {"all_masks", {buf[0].data(), {1, mt, low, low}, DType::kFloat32}},
                    {"all_iou_scores", {buf[1].data(), {1, mt}, DType::kFloat32}},
                    {"all_obj_pointers", {buf[2].data(), {1, mt, hd}, DType::kFloat32}},
                    {"object_score_logits", {buf[3].data(), {1, 1}, DType::kFloat32}},
                };
            });

        suite.memory_encoder = std::make_unique<MockEngine>(
            std::map<std::string, MockSpec>{
                {"vision_feats", {DType::kFloat32, {1, hd, fh, fw}, {}, {}}},
                {"pred_masks_high_res", {DType::kFloat32, {1, 1, img, img}, {}, {}}},
                {"is_mask_from_pts", {DType::kFloat32, {1, 1, 1, 1}, {}, {}}},
                {"is_obj_appearing", {DType::kFloat32, {1, 1, 1, 1}, {}, {}}},
            },
            std::map<std::string, MockSpec>{
                {"maskmem_features", {DType::kFloat32, {1, sm_tok, md}, {}, {}}},
            },
            [=, &fail_mem_enc, &seen_pts_mu,
             &last_seen_high_res_mask](const TensorMap& in, std::vector<std::vector<float>>& buf) {
                if (fail_mem_enc.load())
                    throw std::runtime_error("injected memory_encoder failure");
                const auto* hr_ptr = static_cast<const float*>(in.at("pred_masks_high_res").data);
                {
                    const std::lock_guard<std::mutex> g(seen_pts_mu);
                    last_seen_high_res_mask.assign(hr_ptr,
                                                   hr_ptr + static_cast<std::size_t>(img * img));
                }
                buf.emplace_back(static_cast<std::size_t>(sm_tok * md), 0.2F);
                return TensorMap{
                    {"maskmem_features", {buf[0].data(), {1, sm_tok, md}, DType::kFloat32}},
                };
            });

        EdgeTamVideoRuntime rt(std::move(suite), parsed.metadata, parsed.constants);
        const std::uint32_t h = 8, w = 8;
        std::vector<std::uint8_t> frame(h * w * 3U, 100U);
        std::vector<internal::ImageView> views(
            8, {frame.data(), frame.size(), h, w, 3, internal::ImageFormat::UInt8});
        internal::VideoView clip{{views.data(), views.size()}, {}};

        // Box prompt (2 points -> multimask_output=false): unstable token 0 switches mask to token
        // 2, while pointer token stays token 0 (11.0F, NOT 99.0F!).
        auto s = rt.create_box_tracks(clip, {0, 1, {1.0F, 1.0F, 6.0F, 6.0F}, {}}, {});
        const float expected_prompt_val = std::get<std::vector<float>>(s.prompted_frame.masks)[0];
        check(expected_prompt_val > 6.5F && expected_prompt_val < 7.5F,
              "unstable token-0 mask falls back to best_multi");

        auto p = s.session->start_propagation({0, 3, internal::PropagationDirection::Forward});
        (void)p->next(); // frame 0 (cached cond)
        fail_mem_enc.store(true);
        check_throws<std::runtime_error>([&] { (void)p->next(); },
                                         "injected failure throws on frame 1");
        fail_mem_enc.store(false);
        auto retry_f1 = p->next();
        check(retry_f1.has_value() && retry_f1->metadata.frame_index == 1,
              "propagation cursor retries frame 1 after transient failure");
        check(std::fabs(last_seen_ptr0.load() - 11.0F) < 1e-4F,
              "single-mask stability fallback preserves token-0 object pointer");
        auto f2_unprompted = p->next();
        check(f2_unprompted.has_value() &&
                  std::get<std::vector<float>>(f2_unprompted->masks)[0] < 3.5F,
              "unprompted tracked frame 2 uses label -1");

        // Correction prompt on already-tracked frame 2: failed attempt must not store the point,
        // so retrying with Append observes exactly 1 foreground point + 1 pad point (not 2).
        const internal::PointPrompt corr_pt{{3.0F, 3.0F}, true};
        fail_mem_enc.store(true);
        bool saw_injected_err = false;
        try {
            s.session->points()->update_points({2, 1, {&corr_pt, 1}, internal::PointUpdate::Append},
                                               {});
        } catch (const std::runtime_error& ex) {
            saw_injected_err =
                std::string(ex.what()).find("injected memory_encoder failure") != std::string::npos;
        }
        check(saw_injected_err, "failed correction surfaces injected memory_encoder failure");
        fail_mem_enc.store(false);
        const auto corr_res = s.session->points()->update_points(
            {2, 1, {&corr_pt, 1}, internal::PointUpdate::Append}, {});
        {
            const std::lock_guard<std::mutex> g(seen_pts_mu);
            check(last_seen_labels == std::vector<std::int32_t>{1} &&
                      last_seen_coords.size() == 2U &&
                      std::fabs(last_seen_coords[0] - 24.0F) < 1e-4F &&
                      std::fabs(last_seen_coords[1] - 24.0F) < 1e-4F,
                  "correction retry with Append sends exactly 1 foreground point at (24, 24)");
        }
        const float corr_val = std::get<std::vector<float>>(corr_res.masks)[0];
        check(corr_val > 6.5F, "correction retry with Append produces prompted mask");

        auto p_revisit =
            s.session->start_propagation({2, 2, internal::PropagationDirection::Forward});
        auto revisit_f2 = p_revisit->next();
        check(revisit_f2.has_value() && revisit_f2->metadata.frame_index == 2 &&
                  std::fabs(std::get<std::vector<float>>(revisit_f2->masks)[0] - corr_val) < 1e-5F,
              "revisiting corrected tracked frame 2 preserves prompted mask");

        // Conditioning frame capacity: max_spatial_memory_frames=8, num_maskmem=3 -> max 6 cond
        // frames.
        for (std::uint64_t cf = 3; cf <= 7; ++cf) {
            s.session->points()->update_points(
                {cf, 1, {&corr_pt, 1}, internal::PointUpdate::Replace}, {});
        }
        // Frame 0 + frames 3..7 = 6 conditioning frames; prompting frame 1 (untracked? No, frame 1
        // was tracked; reset and add 6 fresh conditioning frames on frames 0..5, then reject 7th on
        // frame 6!).
        s.session->resetter()->reset();
        for (std::uint64_t cf = 0; cf < 6; ++cf) {
            s.session->points()->update_points(
                {cf, 1, {&corr_pt, 1}, internal::PointUpdate::Replace}, {});
        }
        check_throws<std::invalid_argument>(
            [&] {
                s.session->points()->update_points(
                    {6, 1, {&corr_pt, 1}, internal::PointUpdate::Replace}, {});
            },
            "reject conditioning frame exceeding engine spatial memory profile");

        // Multi-conditioning + all recent non-conditioning pointers fit without dropping any
        // pointer: 6 conditioning pointers on frames 0..5 + propagate frames 5..7 -> frame 7 sees
        // all 6 cond pointers + 1 non-cond pointer (frame 6) = 7 * (32/16) = 14 pointer tokens.
        auto p_all_ptrs =
            s.session->start_propagation({5, 3, internal::PropagationDirection::Forward});
        (void)p_all_ptrs->next(); // frame 5 (cond)
        (void)p_all_ptrs->next(); // frame 6 (non-cond)
        (void)p_all_ptrs->next(); // frame 7 (sees 6 cond + 1 non-cond = 7 pointers -> 14 tokens)
        check(last_seen_ptr_tokens.load() == 14,
              "all conditioning and recent non-conditioning pointers preserved without dropping");

        // Append exactness + scaled coordinate overflow + remove_object failure & retry
        s.session->resetter()->reset();
        const internal::PointPrompt p_init{{2.0F, 4.0F}, true};
        const internal::PointPrompt p_add{{5.0F, 1.0F}, false};
        s.session->points()->update_points({0, 10, {&p_init, 1}, internal::PointUpdate::Replace},
                                           {});
        std::vector<internal::PointPrompt> over_append(8, p_add);
        check_throws<std::invalid_argument>(
            [&] {
                s.session->points()->update_points({0,
                                                    10,
                                                    {over_append.data(), over_append.size()},
                                                    internal::PointUpdate::Append},
                                                   {});
            },
            "rejected append does not mutate stored prompt");
        s.session->points()->update_points({0, 10, {&p_add, 1}, internal::PointUpdate::Append}, {});
        check((last_seen_labels == std::vector<std::int32_t>{1, 0}) &&
                  (last_seen_coords == std::vector<float>{16.0F, 32.0F, 40.0F, 8.0F}),
              "append preserves initial point and appends exact scaled coordinates and label");

        const internal::PointPrompt p_overflow{{std::numeric_limits<float>::max(), 1.0F}, true};
        check_throws<std::invalid_argument>(
            [&] {
                s.session->points()->update_points(
                    {0, 10, {&p_overflow, 1}, internal::PointUpdate::Replace}, {});
            },
            "reject finite point coordinate that overflows float32 when scaled");
        check_throws<std::invalid_argument>(
            [&] {
                s.session->boxes()->update_box(
                    {0, 10, {0.0F, 0.0F, std::numeric_limits<float>::max(), 2.0F}, {}}, {});
            },
            "reject finite box coordinate that overflows float32 when scaled");

        // Backward propagation followed by remove_object preserves surviving object's cached
        // reverse output without recomputing with forward memory (even if engines would throw).
        s.session->resetter()->reset();
        s.session->points()->update_points({2, 10, {&p_init, 1}, internal::PointUpdate::Replace},
                                           {});
        s.session->points()->update_points({2, 20, {&p_init, 1}, internal::PointUpdate::Replace},
                                           {});
        auto p_rev = s.session->start_propagation({2, 3, internal::PropagationDirection::Backward});
        (void)p_rev->next();               // frame 2
        (void)p_rev->next();               // frame 1
        const auto rev_f0 = p_rev->next(); // frame 0 (last_frame_index_ == 0)
        check(rev_f0.has_value() && rev_f0->metadata.frame_index == 0,
              "backward propagation reaches frame 0");
        fail_mem_enc.store(true);
        const auto rm_ok = s.session->objects()->remove_object(20);
        fail_mem_enc.store(false);
        const auto& surv_masks = std::get<std::vector<float>>(rm_ok.frames[0].masks);
        const auto& orig_masks = std::get<std::vector<float>>(rev_f0->masks);
        check(orig_masks.size() == 2U * h * w && surv_masks.size() == h * w &&
                  (rm_ok.frames[0].metadata.object_ids == std::vector<std::int64_t>{10}) &&
                  (rm_ok.frames[0].metadata.removed_object_ids == std::vector<std::int64_t>{20}) &&
                  std::equal(surv_masks.begin(), surv_masks.end(), orig_masks.begin()),
              "remove_object after backward propagation preserves surviving cached logits");

        // Concurrent sessions sharing one runtime with shared staging buffers: input-dependent
        // logits must match serial baselines with zero cross-session contamination.
        auto run_serial = [&](std::uint8_t pix_val) {
            std::vector<std::uint8_t> local_f(h * w * 3U, pix_val);
            std::vector<internal::ImageView> lv(
                3, {local_f.data(), local_f.size(), h, w, 3, internal::ImageFormat::UInt8});
            internal::VideoView lc{{lv.data(), lv.size()}, {}};
            auto st = rt.create_points_tracks(
                lc, {0, 1, {&corr_pt, 1}, internal::PointUpdate::Replace}, {});
            auto tr =
                st.session->start_propagation({0, 3, internal::PropagationDirection::Forward});
            std::vector<std::vector<float>> outs;
            while (auto fr = tr->next())
                outs.push_back(std::get<std::vector<float>>(fr->masks));
            return outs;
        };
        const auto base_20 = run_serial(20U);
        const auto base_220 = run_serial(220U);
        check(base_20.size() == 3U && base_220.size() == 3U && base_20[0][0] != base_220[0][0],
              "serial baselines differ by clip pixel value");

        std::atomic<bool> ok_threads{true};
        auto worker = [&](std::uint8_t pix_val, const std::vector<std::vector<float>>& expected) {
            try {
                for (int iter = 0; iter < 8; ++iter) {
                    const auto got = run_serial(pix_val);
                    if (got != expected)
                        ok_threads.store(false);
                }
            } catch (...) {
                ok_threads.store(false);
            }
        };
        struct JoinGuard {
            std::thread& t;
            ~JoinGuard() {
                if (t.joinable())
                    t.join();
            }
        };
        std::thread t1(worker, 20U, std::cref(base_20));
        JoinGuard g1{t1};
        std::thread t2(worker, 220U, std::cref(base_220));
        JoinGuard g2{t2};
        t1.join();
        t2.join();
        check(ok_threads.load(),
              "concurrent sessions match serial baselines without staging races");

        // Sharp binary mask prompt passed directly to memory_encoder as binary -10/+10 logits at
        // image_size (64x64) without blurring through 16x16 low_res_masks.
        {
            std::vector<std::uint8_t> sharp_f(64U * 64U * 3U, 90U);
            internal::ImageView sv{
                sharp_f.data(), sharp_f.size(), 64U, 64U, 3U, internal::ImageFormat::UInt8};
            internal::VideoView sclip{{&sv, 1U}, {}};
            std::vector<std::uint8_t> stripe_mask(64U * 64U, 0U);
            for (std::size_t idx = 0; idx < stripe_mask.size(); ++idx)
                stripe_mask[idx] = static_cast<std::uint8_t>(idx % 2U);
            auto sm = rt.create_mask_tracks(
                sclip, {0, 1, {{stripe_mask.data(), stripe_mask.size()}, 64U, 64U}}, {});
            (void)sm;
            check(last_seen_high_res_mask.size() == 64U * 64U &&
                      last_seen_high_res_mask[0] == -10.0F && last_seen_high_res_mask[1] == 10.0F,
                  "session passes sharp high-res mask logits directly to memory_encoder");
        }

        // Session-wide byte budget on a long clip with tiny 8x8 frames:
        // RGB = 20 * 192 = 3840 bytes, 1 vision_lru = 8192 bytes, 1 output = 1664 bytes.
        // Cap 16,500 allows creation (3840 + 8192 + 1664 = 13,696) and frame 1 (evicts frame 0
        // vision_lru so 3840 + 8192 + 2 * 1664 = 15,360 <= 16,500), then exhausts on frame 2
        // (3840 + 8192 + 3 * 1664 = 17,024 > 16,500), also proving joint history+vision preflight!
        rt.set_max_session_bytes(16500U);
        std::vector<internal::ImageView> long_views(
            20, {frame.data(), frame.size(), h, w, 3, internal::ImageFormat::UInt8});
        internal::VideoView long_clip{{long_views.data(), long_views.size()}, {}};
        auto s_budget = rt.create_points_tracks(
            long_clip, {0, 1, {&p_init, 1}, internal::PointUpdate::Replace}, {});
        auto p_budget =
            s_budget.session->start_propagation({0, 20, internal::PropagationDirection::Forward});
        check(p_budget->next().has_value(), "frame 0 succeeds within budget");
        check(p_budget->next().has_value(), "frame 1 succeeds within budget after LRU eviction");
        bool hit_budget = false;
        try {
            (void)p_budget->next();
        } catch (const std::invalid_argument& err) {
            hit_budget = std::string(err.what()).find("memory budget") != std::string::npos;
        }
        check(hit_budget, "frame 2 joint vision+history preflight enforces session byte budget");

        // Same-size prompt replacement at exact capacity succeeds by crediting reclaimed bytes.
        rt.set_max_session_bytes(500000U);
        auto s_rep = rt.create_mask_tracks(
            clip, {0, 1, {{std::vector<std::uint8_t>(h * w, 1U).data(), h * w}, h, w}}, {});
        // Tight cap: current usage is rgb (8*192=1536) + 1 cached vision_lru (2048*4=8192)
        // + mask_1024 (64*64*4=16384) + 1 output (1664) = 27776 bytes.
        rt.set_max_session_bytes(27776U);
        std::vector<std::uint8_t> alt_mask(h * w, 0U);
        alt_mask[0] = 1U;
        const auto rep_ok = s_rep.session->masks()->update_mask(
            {0, 1, {{alt_mask.data(), alt_mask.size()}, h, w}}, {});
        check(rep_ok.metadata.frame_index == 0,
              "replacing stored mask prompt at exact byte capacity succeeds");

        // Editing a frame reached by backward propagation uses reverse memory (conditioning at
        // frame 3).
        rt.set_max_session_bytes(500000U);
        s_rep.session->resetter()->reset();
        s_rep.session->points()->update_points({3, 1, {&p_init, 1}, internal::PointUpdate::Replace},
                                               {});
        auto p_bwd_edit =
            s_rep.session->start_propagation({3, 3, internal::PropagationDirection::Backward});
        (void)p_bwd_edit->next(); // frame 3
        (void)p_bwd_edit->next(); // frame 2
        (void)p_bwd_edit->next(); // frame 1 (backward-tracked)
        last_seen_ptr_tokens.store(0);
        s_rep.session->points()->update_points(
            {1, 1, {&corr_pt, 1}, internal::PointUpdate::Replace}, {});
        check(last_seen_ptr_tokens.load() == 4,
              "editing backward-tracked frame preserves backward memory direction");

        // Prompt edit with a 2-entry vision_lru cache reclaims unrelated frame 1 so editing frame 0
        // fits.
        s_rep.session->resetter()->reset();
        s_rep.session->points()->update_points({0, 1, {&p_init, 1}, internal::PointUpdate::Replace},
                                               {});
        auto p_fill =
            s_rep.session->start_propagation({0, 2, internal::PropagationDirection::Forward});
        (void)p_fill->next();
        (void)p_fill->next(); // vision_lru now holds frames 0 and 1 (2 * 8192 = 16,384 B)
        // rgb (1536) + 1 vision_lru (8192) + mask_1024 (16384) + 2 outputs (3328) = 29,440 B;
        // without evicting unrelated frame 1 first, 2 vision_lru would be 37,632 B > 30,000 B.
        rt.set_max_session_bytes(30000U);
        const auto evict_edit = s_rep.session->masks()->update_mask(
            {0, 1, {{alt_mask.data(), alt_mask.size()}, h, w}}, {});
        check(evict_edit.metadata.frame_index == 0,
              "prompt edit evicts unrelated cached vision frame to satisfy session budget");

        // P == 0 zero-pointer path: conditioning at frame 2, forward propagation at frame 0 passes
        // 1 dummy pointer token with 0.0 values/positions and -1e9 mask bias.
        rt.set_max_session_bytes(500000U);
        s_rep.session->resetter()->reset();
        s_rep.session->points()->update_points({2, 1, {&p_init, 1}, internal::PointUpdate::Replace},
                                               {});
        auto p_zero =
            s_rep.session->start_propagation({0, 1, internal::PropagationDirection::Forward});
        (void)p_zero->next();
        check(last_seen_ptr_tokens.load() == 1 && last_seen_ptr0.load() == 0.0F &&
                  last_seen_ptr_pos0.load() == 0.0F && last_seen_ptr_mask0.load() <= -1.0e8F,
              "P==0 passes 1 zeroed dummy pointer token masked with large negative bias");

        // Float32 [0, 1] normalization uses mean/std directly (do_rescale=False), preserving 0.5
        // under non-default rescale_factor=0.01 while rejecting Float32 overshoot overflow.
        PreprocessConfig bad_f32_cfg;
        bad_f32_cfg.image_size = 64;
        bad_f32_cfg.rescale_factor = 1.0;
        bad_f32_cfg.mean = {-2.0e38F, -2.0e38F, -2.0e38F};
        bad_f32_cfg.std = {0.5F, 0.5F, 0.5F};
        check(!normalization_is_finite(bad_f32_cfg),
              "normalization_is_finite rejects Float32 overshoot overflow");

        PreprocessConfig nondefault_scale_cfg;
        nondefault_scale_cfg.image_size = 64;
        nondefault_scale_cfg.rescale_factor = 0.01;
        nondefault_scale_cfg.mean = {0.0F, 0.0F, 0.0F};
        nondefault_scale_cfg.std = {1.0F, 1.0F, 1.0F};
        check(normalization_is_finite(nondefault_scale_cfg),
              "normalization_is_finite accepts non-default rescale_factor");
        const std::vector<float> half_f32(8U * 8U * 3U, 0.5F);
        internal::ImageView half_view;
        half_view.data = half_f32.data();
        half_view.byte_size = half_f32.size() * sizeof(float);
        half_view.height = 8U;
        half_view.width = 8U;
        half_view.channels = 3U;
        half_view.format = internal::ImageFormat::Float32;
        const auto half_out = preprocess_frame(half_view, nondefault_scale_cfg);
        check(!half_out.empty() && std::fabs(half_out[0] - 0.5F) < 1e-6F,
              "preprocess_frame normalizes Float32 [0, 1] pixels without applying rescale_factor");
    }
}

} // namespace

int main() {
    test_metadata_validation();
    test_tracking_lifecycle();
    test_review_regressions();
    return 0;
}
