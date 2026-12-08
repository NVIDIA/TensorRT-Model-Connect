/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/edgetam_video/runtime/pipeline.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <deque>
#include <limits>
#include <map>
#include <nlohmann/json.hpp>
#include <optional>
#include <set>
#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace trtmc::edgetam_video {
namespace {

using Json = nlohmann::json;

constexpr float kNoObjScore = -1024.0F;
constexpr float kMaskedPointerBias = -1.0e9F;
constexpr std::size_t kMaxCachedVisionFrames = 2U;
constexpr std::size_t kMaxResultBytes = 256ULL << 20;

[[noreturn]] void bad_meta(const std::string& msg) {
    throw std::runtime_error("edgetam_video runtime metadata " + msg);
}

Json parse_strict_json(const std::vector<char>& raw) {
    if (std::find(raw.begin(), raw.end(), '\0') != raw.end())
        bad_meta("contains raw NUL bytes");
    std::vector<std::set<std::string>> key_stack;
    try {
        return Json::parse(
            raw.begin(), raw.end(), [&key_stack](int, Json::parse_event_t event, Json& parsed) {
                if (event == Json::parse_event_t::object_start) {
                    key_stack.emplace_back();
                } else if (event == Json::parse_event_t::object_end) {
                    key_stack.pop_back();
                } else if (event == Json::parse_event_t::key &&
                           !key_stack.back().insert(parsed.get<std::string>()).second) {
                    bad_meta("repeats key " + parsed.get<std::string>());
                }
                return true;
            });
    } catch (const Json::exception& error) {
        bad_meta(std::string("is not valid JSON: ") + error.what());
    }
}

const Json& req_field(const Json& obj, const char* name) {
    const auto it = obj.find(name);
    if (it == obj.end() || it->is_null())
        bad_meta(std::string("is missing ") + name);
    return *it;
}

std::int32_t req_int32(const Json& obj, const char* name, std::int32_t min_v,
                       std::int32_t max_v = std::numeric_limits<std::int32_t>::max()) {
    const auto& v = req_field(obj, name);
    if (v.is_boolean() || !v.is_number_integer())
        bad_meta(std::string(name) + " must be an integer");
    std::int64_t parsed = 0;
    if (v.is_number_unsigned()) {
        const auto u = v.get<std::uint64_t>();
        if (u > static_cast<std::uint64_t>(max_v))
            bad_meta(std::string(name) + " exceeds maximum");
        parsed = static_cast<std::int64_t>(u);
    } else {
        parsed = v.get<std::int64_t>();
    }
    if (parsed < min_v || parsed > max_v)
        bad_meta(std::string(name) + " is out of range");
    return static_cast<std::int32_t>(parsed);
}

bool req_bool(const Json& obj, const char* name) {
    const auto& v = req_field(obj, name);
    if (!v.is_boolean())
        bad_meta(std::string(name) + " must be a boolean");
    return v.get<bool>();
}

double req_double(const Json& obj, const char* name) {
    const auto& v = req_field(obj, name);
    if (v.is_boolean() || !v.is_number())
        bad_meta(std::string(name) + " must be a number");
    const double d = v.get<double>();
    if (!std::isfinite(d))
        bad_meta(std::string(name) + " must be finite");
    return d;
}

float req_float32(const Json& obj, const char* name, bool positive = false) {
    const double d = req_double(obj, name);
    if (std::fabs(d) > static_cast<double>(std::numeric_limits<float>::max()))
        bad_meta(std::string(name) + " overflows float32");
    const auto f = static_cast<float>(d);
    if (!std::isfinite(f) || (positive && !(f > 0.0F)))
        bad_meta(std::string(name) + " is invalid in float32");
    return f;
}

std::string req_string(const Json& obj, const char* name) {
    const auto& v = req_field(obj, name);
    if (!v.is_string())
        bad_meta(std::string(name) + " must be a string");
    return v.get<std::string>();
}

std::array<float, 3> req_float3(const Json& obj, const char* name) {
    const auto& v = req_field(obj, name);
    if (!v.is_array() || v.size() != 3U)
        bad_meta(std::string(name) + " must be a 3-element array");
    std::array<float, 3> out{};
    for (std::size_t i = 0; i < 3U; ++i) {
        if (v[i].is_boolean() || !v[i].is_number())
            bad_meta(std::string(name) + " entries must be numbers");
        const double d = v[i].get<double>();
        if (!std::isfinite(d) ||
            std::fabs(d) > static_cast<double>(std::numeric_limits<float>::max()))
            bad_meta(std::string(name) + " entry overflows float32");
        out[i] = static_cast<float>(d);
    }
    return out;
}

std::vector<float> read_const_slice(const Json& offsets, const std::vector<char>& blob,
                                    const char* name, std::size_t expected_floats,
                                    std::vector<std::pair<std::size_t, std::size_t>>& spans) {
    const auto& entry = req_field(offsets, name);
    if (!entry.is_array() || entry.size() != 2U || !entry[0].is_number_unsigned() ||
        !entry[1].is_number_unsigned())
        bad_meta(std::string("constants.") + name + " must be [offset, byte_len]");
    const auto offset = entry[0].get<std::size_t>();
    const auto byte_len = entry[1].get<std::size_t>();
    if (expected_floats > std::numeric_limits<std::size_t>::max() / sizeof(float))
        bad_meta("constant slice size overflow");
    const std::size_t expected_bytes = expected_floats * sizeof(float);
    if (byte_len != expected_bytes || offset % sizeof(float) != 0 || offset > blob.size() ||
        byte_len > blob.size() - offset)
        bad_meta(std::string("constants.") + name + " has invalid bounds");
    const std::size_t end = offset + byte_len;
    for (const auto& [s_beg, s_end] : spans) {
        if (offset < s_end && s_beg < end)
            bad_meta(std::string("constants.") + name + " overlaps another slice");
    }
    spans.emplace_back(offset, end);
    std::vector<float> values(expected_floats);
    if (expected_bytes > 0)
        std::memcpy(values.data(), blob.data() + offset, expected_bytes);
    for (float v : values) {
        if (!std::isfinite(v))
            bad_meta(std::string("constants.") + name + " contains non-finite float");
    }
    return values;
}

bool valid_primary_task(std::string_view task) {
    return task == internal::IFramesPointsToMaskTracks::kTask ||
           task == internal::IFramesBoxToMaskTracks::kTask ||
           task == internal::IFramesMaskToMaskTracks::kTask;
}

void require_empty_config(internal::ConfigView config) {
    if (!config.empty())
        throw internal::ConfigError("edgetam_video accepts no runtime Config keys");
}

std::vector<float> get_1d_sine_pe(const std::vector<int>& offsets, float denom, std::int32_t dim) {
    const std::int32_t pe_dim = dim / 2;
    std::vector<float> inv_freq(static_cast<std::size_t>(pe_dim));
    for (std::int32_t i = 0; i < pe_dim; ++i) {
        const float exp = 2.0F * static_cast<float>(i / 2) / static_cast<float>(pe_dim);
        inv_freq[static_cast<std::size_t>(i)] = std::pow(10000.0F, exp);
    }
    std::vector<float> out(offsets.size() * static_cast<std::size_t>(dim));
    for (std::size_t row = 0; row < offsets.size(); ++row) {
        const float pos = denom > 0.0F ? static_cast<float>(offsets[row]) / denom : 0.0F;
        float* dst = out.data() + row * static_cast<std::size_t>(dim);
        for (std::int32_t i = 0; i < pe_dim; ++i) {
            const float angle = pos / inv_freq[static_cast<std::size_t>(i)];
            dst[i] = std::sin(angle);
            dst[pe_dim + i] = std::cos(angle);
        }
    }
    return out;
}

struct PointInputData {
    std::vector<float> coords;        // [num_pts * 2] in image_size coordinates
    std::vector<std::int32_t> labels; // [num_pts]
};

struct FrameObjectOutput {
    std::vector<float> pred_masks;       // [low_res * low_res]
    std::vector<float> object_pointer;   // [hidden_dim]
    std::vector<float> maskmem_features; // [spatial_tokens * mem_dim]
    float object_score_logit{0.0F};
};

struct ObjectTrackState {
    std::map<std::uint64_t, PointInputData> point_inputs;
    std::map<std::uint64_t, std::vector<float>> mask_inputs; // [image_size * image_size]
    std::map<std::uint64_t, FrameObjectOutput> cond_outputs;
    std::vector<std::uint64_t> cond_insertion_order;
    std::map<std::uint64_t, FrameObjectOutput> non_cond_outputs;
    std::unordered_set<std::uint64_t> frames_tracked;
    std::unordered_set<std::uint64_t> prompted_non_cond_frames;
    std::map<std::uint64_t, bool> frame_reverse_dir;

    void set_cond_output(std::uint64_t frame_idx, FrameObjectOutput out) {
        if (cond_outputs.find(frame_idx) == cond_outputs.end())
            cond_insertion_order.push_back(frame_idx);
        cond_outputs[frame_idx] = std::move(out);
    }
};

class EdgeTamVideoSession;

class EdgeTamVideoPropagation final : public internal::ITrackPropagation {
  public:
    EdgeTamVideoPropagation(EdgeTamVideoSession& session, internal::PropagationRange range)
        : session_(session), range_(range) {}

    std::optional<internal::TrackFrameResult> next() override;

    void cancel() noexcept override { cancelled_ = true; }

  private:
    EdgeTamVideoSession& session_;
    internal::PropagationRange range_;
    std::uint64_t emitted_{0};
    bool cancelled_{false};
};

class EdgeTamVideoSession final : public internal::IMaskTrackSession,
                                  public internal::IPointsTrackEditor,
                                  public internal::IBoxTrackEditor,
                                  public internal::IMaskTrackEditor,
                                  public internal::ITrackObjectRemoval,
                                  public internal::ITrackReset {
  public:
    EdgeTamVideoSession(EdgeTamVideoRuntime& runtime, internal::VideoView clip)
        : runtime_(runtime) {
        if (clip.frames.empty())
            throw std::invalid_argument("edgetam_video requires at least one video frame");
        if (!clip.timestamps_seconds.empty()) {
            if (clip.timestamps_seconds.size() != clip.frames.size())
                throw std::invalid_argument(
                    "edgetam_video timestamps count must match frame count");
            double prev = -std::numeric_limits<double>::infinity();
            for (double ts : clip.timestamps_seconds) {
                if (!std::isfinite(ts) || ts < prev)
                    throw std::invalid_argument(
                        "edgetam_video timestamps must be finite and nondecreasing");
                prev = ts;
            }
        }
        orig_height_ = clip.frames[0].height;
        orig_width_ = clip.frames[0].width;
        if (orig_height_ == 0 || orig_width_ == 0 ||
            orig_height_ > static_cast<std::uint32_t>(kMaxImageDim) ||
            orig_width_ > static_cast<std::uint32_t>(kMaxImageDim))
            throw std::invalid_argument("edgetam_video clip frame dimensions are invalid");

        const auto plane =
            static_cast<std::size_t>(orig_height_) * static_cast<std::size_t>(orig_width_);
        if (plane > kMaxFramePixels)
            throw std::invalid_argument("edgetam_video frame exceeds pixel budget");
        clip_format_ = clip.frames[0].format;
        if (clip_format_ != internal::ImageFormat::UInt8 &&
            clip_format_ != internal::ImageFormat::Float32)
            throw std::invalid_argument("edgetam_video unsupported clip image format");

        frame_rgb_elems_ = plane * 3U;
        const std::size_t elem_bytes =
            clip_format_ == internal::ImageFormat::Float32 ? sizeof(float) : sizeof(std::uint8_t);
        const std::size_t frame_bytes = frame_rgb_elems_ * elem_bytes;
        const std::size_t cap = runtime_.max_session_bytes();
        if (clip.frames.size() > cap / frame_bytes)
            throw std::invalid_argument(
                "edgetam_video clip exceeds retained session memory budget");

        num_frames_ = clip.frames.size();
        rgb_retained_bytes_ = num_frames_ * frame_bytes;
        if (clip_format_ == internal::ImageFormat::Float32) {
            f32_frames_data_.resize(num_frames_ * frame_rgb_elems_);
            for (std::size_t idx = 0; idx < num_frames_; ++idx) {
                const auto& frame = clip.frames[idx];
                if (frame.height != orig_height_ || frame.width != orig_width_ ||
                    frame.channels != 3U || frame.format != internal::ImageFormat::Float32 ||
                    frame.data == nullptr || frame.byte_size != frame_bytes)
                    throw std::invalid_argument(
                        "edgetam_video requires uniform valid Float32 RGB frames across a clip");
                const auto* src = static_cast<const float*>(frame.data);
                for (std::size_t p = 0; p < frame_rgb_elems_; ++p) {
                    if (!std::isfinite(src[p]) || src[p] < 0.0F || src[p] > 1.0F)
                        throw std::invalid_argument(
                            "edgetam_video Float32 RGB pixels must be finite and lie in [0, 1]");
                }
                std::memcpy(f32_frames_data_.data() + idx * frame_rgb_elems_, src, frame_bytes);
            }
        } else {
            rgb_frames_data_.resize(rgb_retained_bytes_);
            for (std::size_t idx = 0; idx < num_frames_; ++idx) {
                const auto& frame = clip.frames[idx];
                if (frame.height != orig_height_ || frame.width != orig_width_ ||
                    frame.format != internal::ImageFormat::UInt8)
                    throw std::invalid_argument(
                        "edgetam_video requires uniform UInt8 RGB frames across a clip");
                const auto rgb = image_view_to_rgb8(frame);
                std::memcpy(rgb_frames_data_.data() + idx * frame_rgb_elems_, rgb.data(),
                            frame_bytes);
            }
        }
    }

    internal::IPointsTrackEditor* points() noexcept override { return this; }
    internal::IBoxTrackEditor* boxes() noexcept override { return this; }
    internal::IMaskTrackEditor* masks() noexcept override { return this; }
    internal::ITrackObjectRemoval* objects() noexcept override { return this; }
    internal::ITrackReset* resetter() noexcept override { return this; }

    internal::TrackFrameResult update_points(const internal::FrameObjectPoints& input,
                                             internal::ConfigView config) override {
        require_empty_config(config);
        validate_frame_index(input.frame_index);
        if (input.points.empty())
            throw std::invalid_argument("edgetam_video point prompt requires at least one point");
        if (input.update != internal::PointUpdate::Replace &&
            input.update != internal::PointUpdate::Append)
            throw std::invalid_argument("edgetam_video unknown point update mode");

        const auto max_pts = static_cast<std::size_t>(runtime_.metadata().max_points_per_prompt);
        const auto obj_it = obj_id_to_idx_.find(input.object_id);
        std::size_t existing_count = 0U;
        if (input.update == internal::PointUpdate::Append && obj_it != obj_id_to_idx_.end()) {
            const auto& st = objects_[obj_it->second];
            const auto pt_it = st.point_inputs.find(input.frame_index);
            if (pt_it != st.point_inputs.end())
                existing_count = pt_it->second.labels.size();
        }
        if (input.points.size() > max_pts - existing_count)
            throw std::invalid_argument("edgetam_video point prompt exceeds max_points_per_prompt");

        PointInputData incoming = normalize_points(input.points);
        PointInputData merged;
        if (existing_count > 0U)
            merged = objects_[obj_it->second].point_inputs.at(input.frame_index);
        merged.coords.insert(merged.coords.end(), incoming.coords.begin(), incoming.coords.end());
        merged.labels.insert(merged.labels.end(), incoming.labels.begin(), incoming.labels.end());
        return apply_prompt_transactional(input.object_id, input.frame_index, std::move(merged),
                                          std::nullopt);
    }

    internal::TrackFrameResult update_box(const internal::FrameObjectBox& input,
                                          internal::ConfigView config) override {
        require_empty_config(config);
        validate_frame_index(input.frame_index);
        validate_box(input.box);

        const auto max_pts = static_cast<std::size_t>(runtime_.metadata().max_points_per_prompt);
        if (2U + input.correction_points.size() > max_pts)
            throw std::invalid_argument(
                "edgetam_video box + correction points exceed max_points_per_prompt");

        const float sx = static_cast<float>(runtime_.metadata().preprocess.image_size) /
                         static_cast<float>(orig_width_);
        const float sy = static_cast<float>(runtime_.metadata().preprocess.image_size) /
                         static_cast<float>(orig_height_);
        const float min_c = -2.0F * static_cast<float>(runtime_.metadata().preprocess.image_size);
        const float max_c = 3.0F * static_cast<float>(runtime_.metadata().preprocess.image_size);
        PointInputData data;
        data.coords = {input.box.x_min * sx, input.box.y_min * sy, input.box.x_max * sx,
                       input.box.y_max * sy};
        for (float v : data.coords) {
            if (!std::isfinite(v) || v < min_c || v > max_c)
                throw std::invalid_argument(
                    "edgetam_video box prompt coordinates are outside the supported domain");
        }
        data.labels = {2, 3};
        if (!input.correction_points.empty()) {
            const auto corr = normalize_points(input.correction_points);
            data.coords.insert(data.coords.end(), corr.coords.begin(), corr.coords.end());
            data.labels.insert(data.labels.end(), corr.labels.begin(), corr.labels.end());
        }

        return apply_prompt_transactional(input.object_id, input.frame_index, std::move(data),
                                          std::nullopt);
    }

    internal::TrackFrameResult update_mask(const internal::FrameObjectBinaryMask& input,
                                           internal::ConfigView config) override {
        require_empty_config(config);
        validate_frame_index(input.frame_index);
        if (input.mask.height != orig_height_ || input.mask.width != orig_width_)
            throw std::invalid_argument("edgetam_video binary mask must match frame dimensions");
        const auto area =
            static_cast<std::size_t>(orig_height_) * static_cast<std::size_t>(orig_width_);
        if (input.mask.values.size() != area)
            throw std::invalid_argument("edgetam_video binary mask element count mismatch");

        std::vector<float> mask_orig(area);
        for (std::size_t i = 0; i < area; ++i) {
            if (input.mask.values[i] > 1U)
                throw std::invalid_argument("edgetam_video binary mask values must be 0 or 1");
            mask_orig[i] = input.mask.values[i] ? 1.0F : 0.0F;
        }

        const std::int32_t target = runtime_.metadata().preprocess.image_size;
        std::vector<float> mask_1024;
        if (static_cast<std::int32_t>(orig_height_) != target ||
            static_cast<std::int32_t>(orig_width_) != target) {
            mask_1024 =
                resize_float_bilinear_aa(mask_orig.data(), static_cast<std::int32_t>(orig_height_),
                                         static_cast<std::int32_t>(orig_width_), target, target);
            for (float& v : mask_1024)
                v = v >= 0.5F ? 1.0F : 0.0F;
        } else {
            mask_1024 = std::move(mask_orig);
        }

        return apply_prompt_transactional(input.object_id, input.frame_index, std::nullopt,
                                          std::move(mask_1024));
    }

    internal::TrackClipResult remove_object(std::int64_t object_id) override {
        const auto it = obj_id_to_idx_.find(object_id);
        if (it == obj_id_to_idx_.end())
            throw std::invalid_argument("edgetam_video object_id not found in session");
        const std::size_t rm_idx = it->second;

        if (obj_ids_.size() == 1U) {
            internal::TrackFrameResult snap;
            snap.metadata.frame_index = last_frame_index_;
            snap.metadata.height = orig_height_;
            snap.metadata.width = orig_width_;
            snap.metadata.removed_object_ids = std::vector<std::int64_t>{object_id};
            snap.mask_kind = internal::MaskKind::Logits;
            snap.masks = std::vector<float>{};
            internal::TrackClipResult clip_res;
            clip_res.frames.push_back(std::move(snap));
            obj_ids_.clear();
            objects_.clear();
            obj_id_to_idx_.clear();
            return clip_res;
        }

        // Refresh remaining objects BEFORE erasing object_id so an inference failure leaves the
        // session intact. Reuse cached cond_outputs or non_cond_outputs on last_frame_index_ so
        // removing an object after backward propagation preserves reverse-tracked outputs.
        const auto& meta = runtime_.metadata();
        const std::size_t rem_objs = obj_ids_.size() - 1U;
        require_result_budget(rem_objs);
        const std::size_t low_area = static_cast<std::size_t>(meta.low_res_mask_size) *
                                     static_cast<std::size_t>(meta.low_res_mask_size);
        std::vector<float> all_low_res(rem_objs * low_area);
        std::vector<float> all_scores(rem_objs);
        std::vector<std::optional<FrameObjectOutput>> pending_non_cond(obj_ids_.size());
        std::size_t new_slots = 0U;
        std::size_t out_slot = 0U;

        for (std::size_t idx = 0; idx < obj_ids_.size(); ++idx) {
            if (idx == rm_idx)
                continue;
            const auto& st = objects_[idx];
            if (st.cond_outputs.find(last_frame_index_) == st.cond_outputs.end() &&
                st.non_cond_outputs.find(last_frame_index_) == st.non_cond_outputs.end()) {
                ++new_slots;
            }
        }
        const std::size_t rem_pending_bytes = new_slots * frame_output_bytes();
        if (new_slots > 0U)
            (void)get_vision_features(last_frame_index_, rem_pending_bytes, 0U);
        else
            require_session_budget(0U);

        for (std::size_t idx = 0; idx < obj_ids_.size(); ++idx) {
            if (idx == rm_idx)
                continue;
            const auto& st = objects_[idx];
            const auto cond_it = st.cond_outputs.find(last_frame_index_);
            const auto nc_it = st.non_cond_outputs.find(last_frame_index_);
            if (cond_it != st.cond_outputs.end()) {
                std::copy(cond_it->second.pred_masks.begin(), cond_it->second.pred_masks.end(),
                          all_low_res.begin() + static_cast<std::ptrdiff_t>(out_slot * low_area));
                all_scores[out_slot] = cond_it->second.object_score_logit;
            } else if (nc_it != st.non_cond_outputs.end()) {
                std::copy(nc_it->second.pred_masks.begin(), nc_it->second.pred_masks.end(),
                          all_low_res.begin() + static_cast<std::ptrdiff_t>(out_slot * low_area));
                all_scores[out_slot] = nc_it->second.object_score_logit;
            } else {
                FrameObjectOutput cur = run_single_object_frame(
                    &st, last_frame_index_, /*is_init_cond=*/false, nullptr, nullptr,
                    /*reverse=*/false, rem_pending_bytes, 0U);
                std::copy(cur.pred_masks.begin(), cur.pred_masks.end(),
                          all_low_res.begin() + static_cast<std::ptrdiff_t>(out_slot * low_area));
                all_scores[out_slot] = cur.object_score_logit;
                pending_non_cond[idx] = std::move(cur);
            }
            ++out_slot;
        }

        auto upscaled = resize_float_bilinear_half_pixel(
            all_low_res.data(), static_cast<std::int32_t>(rem_objs), meta.low_res_mask_size,
            meta.low_res_mask_size, static_cast<std::int32_t>(orig_height_),
            static_cast<std::int32_t>(orig_width_));

        std::vector<std::int64_t> next_obj_ids = obj_ids_;
        next_obj_ids.erase(next_obj_ids.begin() + static_cast<std::ptrdiff_t>(rm_idx));
        std::vector<std::int64_t> snap_obj_ids = next_obj_ids;
        std::vector<std::int64_t> removed_ids{object_id};

        using OutMap = std::map<std::uint64_t, FrameObjectOutput>;
        using FrameSet = std::unordered_set<std::uint64_t>;
        std::vector<OutMap::node_type> staged_nc_nodes(obj_ids_.size());
        std::vector<FrameSet::node_type> staged_trk_nodes(obj_ids_.size());
        for (std::size_t idx = 0; idx < obj_ids_.size(); ++idx) {
            if (!pending_non_cond[idx].has_value())
                continue;
            if (objects_[idx].non_cond_outputs.find(last_frame_index_) ==
                objects_[idx].non_cond_outputs.end()) {
                OutMap tmp_m;
                tmp_m.emplace(last_frame_index_, std::move(*pending_non_cond[idx]));
                staged_nc_nodes[idx] = tmp_m.extract(last_frame_index_);
            }
            if (objects_[idx].frames_tracked.find(last_frame_index_) ==
                objects_[idx].frames_tracked.end()) {
                objects_[idx].frames_tracked.reserve(objects_[idx].frames_tracked.size() + 1U);
                FrameSet tmp_s;
                tmp_s.insert(last_frame_index_);
                staged_trk_nodes[idx] = tmp_s.extract(last_frame_index_);
            }
        }

        internal::TrackFrameResult snap;
        snap.metadata.frame_index = last_frame_index_;
        snap.metadata.height = orig_height_;
        snap.metadata.width = orig_width_;
        snap.metadata.object_ids = std::move(snap_obj_ids);
        snap.metadata.removed_object_ids = std::move(removed_ids);
        snap.metadata.tracker_scores = std::move(all_scores);
        snap.mask_kind = internal::MaskKind::Logits;
        snap.masks = std::move(upscaled);
        internal::TrackClipResult clip_res;
        clip_res.frames.push_back(std::move(snap));

        for (std::size_t idx = 0; idx < obj_ids_.size(); ++idx) {
            if (!staged_nc_nodes[idx].empty()) {
                objects_[idx].non_cond_outputs.insert(std::move(staged_nc_nodes[idx]));
            } else if (pending_non_cond[idx].has_value()) {
                objects_[idx].non_cond_outputs.find(last_frame_index_)->second =
                    std::move(*pending_non_cond[idx]);
            }
            if (!staged_trk_nodes[idx].empty())
                objects_[idx].frames_tracked.insert(std::move(staged_trk_nodes[idx]));
        }
        obj_ids_.swap(next_obj_ids);
        objects_.erase(objects_.begin() + static_cast<std::ptrdiff_t>(rm_idx));
        obj_id_to_idx_.erase(object_id);
        for (auto& kv : obj_id_to_idx_) {
            if (kv.second > rm_idx)
                --kv.second;
        }
        return clip_res;
    }

    void reset() override {
        obj_ids_.clear();
        obj_id_to_idx_.clear();
        objects_.clear();
        last_frame_index_ = 0;
    }

    std::unique_ptr<internal::ITrackPropagation>
    start_propagation(internal::PropagationRange range) override {
        if (obj_ids_.empty())
            throw std::invalid_argument(
                "edgetam_video requires at least one prompted object before propagation");
        validate_frame_index(range.start_frame);
        if (range.frame_count == 0)
            throw std::invalid_argument("edgetam_video propagation requires positive frame_count");
        const std::uint64_t avail = range.direction == internal::PropagationDirection::Forward
                                        ? num_frames_ - range.start_frame
                                        : range.start_frame + 1U;
        if (range.frame_count > avail)
            throw std::invalid_argument("edgetam_video propagation range exceeds clip bounds");
        return std::make_unique<EdgeTamVideoPropagation>(*this, range);
    }

    internal::TrackFrameResult infer_frame(std::uint64_t frame_idx, bool reverse) {
        validate_frame_index(frame_idx);
        if (obj_ids_.empty())
            throw std::invalid_argument("edgetam_video has no objects to track");

        const auto& meta = runtime_.metadata();
        const std::size_t num_objs = obj_ids_.size();
        require_result_budget(num_objs);
        const std::size_t low_area = static_cast<std::size_t>(meta.low_res_mask_size) *
                                     static_cast<std::size_t>(meta.low_res_mask_size);
        std::vector<float> all_low_res(num_objs * low_area);
        std::vector<float> all_scores(num_objs);
        std::vector<std::optional<FrameObjectOutput>> pending_non_cond(num_objs);
        std::size_t new_slots = 0U;
        for (std::size_t obj_idx = 0; obj_idx < num_objs; ++obj_idx) {
            const auto& st = objects_[obj_idx];
            if (st.cond_outputs.find(frame_idx) == st.cond_outputs.end() &&
                st.non_cond_outputs.find(frame_idx) == st.non_cond_outputs.end()) {
                ++new_slots;
            }
        }
        const std::size_t pending_bytes = new_slots * frame_output_bytes();
        if (new_slots > 0U)
            (void)get_vision_features(frame_idx, pending_bytes, 0U);
        else
            require_session_budget(0U);

        for (std::size_t obj_idx = 0; obj_idx < num_objs; ++obj_idx) {
            const auto& st = objects_[obj_idx];
            const auto cond_it = st.cond_outputs.find(frame_idx);
            const auto nc_it = st.non_cond_outputs.find(frame_idx);
            if (cond_it != st.cond_outputs.end()) {
                std::copy(cond_it->second.pred_masks.begin(), cond_it->second.pred_masks.end(),
                          all_low_res.begin() + static_cast<std::ptrdiff_t>(obj_idx * low_area));
                all_scores[obj_idx] = cond_it->second.object_score_logit;
            } else if (st.prompted_non_cond_frames.find(frame_idx) !=
                           st.prompted_non_cond_frames.end() &&
                       nc_it != st.non_cond_outputs.end()) {
                std::copy(nc_it->second.pred_masks.begin(), nc_it->second.pred_masks.end(),
                          all_low_res.begin() + static_cast<std::ptrdiff_t>(obj_idx * low_area));
                all_scores[obj_idx] = nc_it->second.object_score_logit;
            } else {
                FrameObjectOutput cur =
                    run_single_object_frame(&st, frame_idx, /*is_init_cond=*/false, nullptr,
                                            nullptr, reverse, pending_bytes, 0U);
                std::copy(cur.pred_masks.begin(), cur.pred_masks.end(),
                          all_low_res.begin() + static_cast<std::ptrdiff_t>(obj_idx * low_area));
                all_scores[obj_idx] = cur.object_score_logit;
                pending_non_cond[obj_idx] = std::move(cur);
            }
        }

        auto upscaled = resize_float_bilinear_half_pixel(
            all_low_res.data(), static_cast<std::int32_t>(num_objs), meta.low_res_mask_size,
            meta.low_res_mask_size, static_cast<std::int32_t>(orig_height_),
            static_cast<std::int32_t>(orig_width_));

        using OutMap = std::map<std::uint64_t, FrameObjectOutput>;
        using FrameSet = std::unordered_set<std::uint64_t>;
        using DirMap = std::map<std::uint64_t, bool>;
        std::vector<OutMap::node_type> prop_nc_nodes(num_objs);
        std::vector<FrameSet::node_type> prop_trk_nodes(num_objs);
        std::vector<DirMap::node_type> prop_dir_nodes(num_objs);
        for (std::size_t obj_idx = 0; obj_idx < num_objs; ++obj_idx) {
            if (!pending_non_cond[obj_idx].has_value())
                continue;
            if (objects_[obj_idx].non_cond_outputs.find(frame_idx) ==
                objects_[obj_idx].non_cond_outputs.end()) {
                OutMap tmp;
                tmp.emplace(frame_idx, std::move(*pending_non_cond[obj_idx]));
                prop_nc_nodes[obj_idx] = tmp.extract(frame_idx);
            }
            if (objects_[obj_idx].frames_tracked.find(frame_idx) ==
                objects_[obj_idx].frames_tracked.end()) {
                objects_[obj_idx].frames_tracked.reserve(objects_[obj_idx].frames_tracked.size() +
                                                         1U);
                FrameSet tmp;
                tmp.insert(frame_idx);
                prop_trk_nodes[obj_idx] = tmp.extract(frame_idx);
            }
            if (objects_[obj_idx].frame_reverse_dir.find(frame_idx) ==
                objects_[obj_idx].frame_reverse_dir.end()) {
                DirMap tmp;
                tmp.emplace(frame_idx, reverse);
                prop_dir_nodes[obj_idx] = tmp.extract(frame_idx);
            }
        }

        internal::TrackFrameResult res;
        res.metadata.frame_index = frame_idx;
        res.metadata.height = orig_height_;
        res.metadata.width = orig_width_;
        res.metadata.object_ids = obj_ids_;
        res.metadata.tracker_scores = std::move(all_scores);
        res.mask_kind = internal::MaskKind::Logits;
        res.masks = std::move(upscaled);

        for (std::size_t obj_idx = 0; obj_idx < num_objs; ++obj_idx) {
            if (!prop_nc_nodes[obj_idx].empty()) {
                objects_[obj_idx].non_cond_outputs.insert(std::move(prop_nc_nodes[obj_idx]));
            } else if (pending_non_cond[obj_idx].has_value()) {
                objects_[obj_idx].non_cond_outputs.find(frame_idx)->second =
                    std::move(*pending_non_cond[obj_idx]);
            }
            if (!prop_trk_nodes[obj_idx].empty())
                objects_[obj_idx].frames_tracked.insert(std::move(prop_trk_nodes[obj_idx]));
            if (!prop_dir_nodes[obj_idx].empty()) {
                objects_[obj_idx].frame_reverse_dir.insert(std::move(prop_dir_nodes[obj_idx]));
            } else if (pending_non_cond[obj_idx].has_value()) {
                objects_[obj_idx].frame_reverse_dir.find(frame_idx)->second = reverse;
            }
        }
        last_frame_index_ = frame_idx;
        return res;
    }

  private:
    void validate_frame_index(std::uint64_t idx) const {
        if (idx >= num_frames_)
            throw std::invalid_argument("edgetam_video frame_index is out of bounds");
    }

    std::size_t frame_output_bytes() const noexcept {
        const auto& meta = runtime_.metadata();
        const std::size_t low_elems = static_cast<std::size_t>(meta.low_res_mask_size) *
                                      static_cast<std::size_t>(meta.low_res_mask_size);
        const std::size_t ptr_elems = static_cast<std::size_t>(meta.hidden_dim);
        const std::size_t mem_elems =
            static_cast<std::size_t>(meta.spatial_memory_tokens_per_frame) *
            static_cast<std::size_t>(meta.mem_dim);
        return (low_elems + ptr_elems + mem_elems) * sizeof(float);
    }

    std::size_t vision_feature_bytes() const noexcept {
        const auto& meta = runtime_.metadata();
        const std::size_t low_plane = static_cast<std::size_t>(meta.low_res_mask_size) *
                                      static_cast<std::size_t>(meta.low_res_mask_size);
        const std::size_t mid_plane = static_cast<std::size_t>(meta.feature_height * 2) *
                                      static_cast<std::size_t>(meta.feature_width * 2);
        const std::size_t top_plane = static_cast<std::size_t>(meta.feature_height) *
                                      static_cast<std::size_t>(meta.feature_width);
        const std::size_t hd = static_cast<std::size_t>(meta.hidden_dim);
        return (low_plane * (hd / 8U) + mid_plane * (hd / 4U) + top_plane * hd) * sizeof(float);
    }

    std::size_t current_session_bytes() const noexcept {
        const std::size_t out_bytes = frame_output_bytes();
        std::size_t total = rgb_retained_bytes_ + vision_lru_.size() * vision_feature_bytes();
        for (const auto& st : objects_) {
            total += (st.cond_outputs.size() + st.non_cond_outputs.size()) * out_bytes;
            for (const auto& [_, pt] : st.point_inputs)
                total += pt.coords.size() * sizeof(float) + pt.labels.size() * sizeof(std::int32_t);
            for (const auto& [_, mk] : st.mask_inputs)
                total += mk.size() * sizeof(float);
        }
        return total;
    }

    void require_result_budget(std::size_t num_objs) const {
        const std::size_t frame_elems =
            static_cast<std::size_t>(orig_height_) * static_cast<std::size_t>(orig_width_);
        const std::size_t per_obj_bytes = frame_elems * sizeof(float);
        if (per_obj_bytes > 0U && num_objs > kMaxResultBytes / per_obj_bytes)
            throw std::invalid_argument(
                "edgetam_video full-resolution output masks exceed result memory budget");
    }

    void require_session_budget(std::size_t additional_bytes,
                                std::size_t reclaimed_bytes = 0U) const {
        const std::size_t used = current_session_bytes();
        const std::size_t net_used = used > reclaimed_bytes ? (used - reclaimed_bytes) : 0U;
        const std::size_t cap = runtime_.max_session_bytes();
        if (net_used > cap || additional_bytes > cap - net_used)
            throw std::invalid_argument("edgetam_video session state exceeds memory budget");
    }

    internal::TrackFrameResult
    apply_prompt_transactional(std::int64_t object_id, std::uint64_t frame_idx,
                               std::optional<PointInputData> pts,
                               std::optional<std::vector<float>> mask_1024) {
        const auto& meta = runtime_.metadata();
        const std::int32_t splits = meta.hidden_dim / meta.mem_dim;
        const std::int32_t ptr_cond_limit =
            (meta.max_object_pointer_tokens / splits) - (meta.max_object_pointers_in_encoder - 1);
        const std::int32_t max_cond_allowed =
            std::min(meta.max_spatial_memory_frames - (meta.num_maskmem - 1), ptr_cond_limit);

        const auto existing_it = obj_id_to_idx_.find(object_id);
        const bool is_new_obj = (existing_it == obj_id_to_idx_.end());
        const std::size_t final_num_objs = obj_ids_.size() + (is_new_obj ? 1U : 0U);
        require_result_budget(final_num_objs);

        const ObjectTrackState empty_state{};
        const ObjectTrackState& target_state =
            is_new_obj ? empty_state : objects_[existing_it->second];
        const bool is_init_cond = is_new_obj || (target_state.frames_tracked.find(frame_idx) ==
                                                 target_state.frames_tracked.end());

        if (is_init_cond &&
            target_state.cond_outputs.find(frame_idx) == target_state.cond_outputs.end()) {
            if (static_cast<std::int32_t>(target_state.cond_outputs.size()) >= max_cond_allowed) {
                throw std::invalid_argument(
                    "edgetam_video conditioning frame count exceeds engine memory profile");
            }
        }

        std::size_t reclaimed_bytes = 0U;
        if (!is_new_obj) {
            const auto old_pt = target_state.point_inputs.find(frame_idx);
            if (old_pt != target_state.point_inputs.end()) {
                reclaimed_bytes += old_pt->second.coords.size() * sizeof(float) +
                                   old_pt->second.labels.size() * sizeof(std::int32_t);
            }
            const auto old_mk = target_state.mask_inputs.find(frame_idx);
            if (old_mk != target_state.mask_inputs.end())
                reclaimed_bytes += old_mk->second.size() * sizeof(float);
        }

        std::size_t extra_bytes = 0U;
        if (pts.has_value())
            extra_bytes +=
                pts->coords.size() * sizeof(float) + pts->labels.size() * sizeof(std::int32_t);
        if (mask_1024.has_value())
            extra_bytes += mask_1024->size() * sizeof(float);
        const bool adds_target_out =
            is_init_cond
                ? (target_state.cond_outputs.find(frame_idx) == target_state.cond_outputs.end())
                : (target_state.non_cond_outputs.find(frame_idx) ==
                   target_state.non_cond_outputs.end());
        std::size_t new_out_slots = adds_target_out ? 1U : 0U;
        for (std::size_t idx = 0; idx < obj_ids_.size(); ++idx) {
            if (!is_new_obj && idx == existing_it->second)
                continue;
            const auto& st = objects_[idx];
            if (st.cond_outputs.find(frame_idx) == st.cond_outputs.end() &&
                st.non_cond_outputs.find(frame_idx) == st.non_cond_outputs.end())
                ++new_out_slots;
        }
        const std::size_t pending_prompt_bytes = extra_bytes + new_out_slots * frame_output_bytes();
        evict_unrelated_vision_for_budget(frame_idx, pending_prompt_bytes, reclaimed_bytes);
        require_session_budget(pending_prompt_bytes, reclaimed_bytes);

        // Compute candidate output for the prompted object and any sibling objects BEFORE mutating
        // session state. Preserve the last propagation direction when editing a tracked frame.
        bool target_reverse = false;
        if (!is_init_cond) {
            const auto dir_it = target_state.frame_reverse_dir.find(frame_idx);
            if (dir_it != target_state.frame_reverse_dir.end())
                target_reverse = dir_it->second;
        }
        FrameObjectOutput prompted_out =
            run_single_object_frame(&target_state, frame_idx, is_init_cond, pts ? &*pts : nullptr,
                                    mask_1024 ? &*mask_1024 : nullptr, target_reverse,
                                    pending_prompt_bytes, reclaimed_bytes);

        const std::size_t target_idx = is_new_obj ? obj_ids_.size() : existing_it->second;
        const std::size_t low_area = static_cast<std::size_t>(meta.low_res_mask_size) *
                                     static_cast<std::size_t>(meta.low_res_mask_size);
        std::vector<float> all_low_res(final_num_objs * low_area);
        std::vector<float> all_scores(final_num_objs);
        std::vector<std::optional<FrameObjectOutput>> sibling_non_cond(obj_ids_.size());

        for (std::size_t idx = 0; idx < obj_ids_.size(); ++idx) {
            if (!is_new_obj && idx == target_idx)
                continue;
            const auto& st = objects_[idx];
            const auto c_it = st.cond_outputs.find(frame_idx);
            const auto n_it = st.non_cond_outputs.find(frame_idx);
            if (c_it != st.cond_outputs.end()) {
                std::copy(c_it->second.pred_masks.begin(), c_it->second.pred_masks.end(),
                          all_low_res.begin() + static_cast<std::ptrdiff_t>(idx * low_area));
                all_scores[idx] = c_it->second.object_score_logit;
            } else if (st.prompted_non_cond_frames.find(frame_idx) !=
                           st.prompted_non_cond_frames.end() &&
                       n_it != st.non_cond_outputs.end()) {
                std::copy(n_it->second.pred_masks.begin(), n_it->second.pred_masks.end(),
                          all_low_res.begin() + static_cast<std::ptrdiff_t>(idx * low_area));
                all_scores[idx] = n_it->second.object_score_logit;
            } else {
                const auto dir_it = st.frame_reverse_dir.find(frame_idx);
                const bool sib_rev =
                    (dir_it != st.frame_reverse_dir.end()) ? dir_it->second : false;
                FrameObjectOutput sib = run_single_object_frame(
                    &st, frame_idx, /*is_init_cond=*/false, nullptr, nullptr, sib_rev,
                    pending_prompt_bytes, reclaimed_bytes);
                std::copy(sib.pred_masks.begin(), sib.pred_masks.end(),
                          all_low_res.begin() + static_cast<std::ptrdiff_t>(idx * low_area));
                all_scores[idx] = sib.object_score_logit;
                sibling_non_cond[idx] = std::move(sib);
            }
        }

        std::copy(prompted_out.pred_masks.begin(), prompted_out.pred_masks.end(),
                  all_low_res.begin() + static_cast<std::ptrdiff_t>(target_idx * low_area));
        all_scores[target_idx] = prompted_out.object_score_logit;

        auto upscaled = resize_float_bilinear_half_pixel(
            all_low_res.data(), static_cast<std::int32_t>(final_num_objs), meta.low_res_mask_size,
            meta.low_res_mask_size, static_cast<std::int32_t>(orig_height_),
            static_cast<std::int32_t>(orig_width_));

        // Pre-allocate all map/set nodes and result vectors before mutating session state, without
        // copying existing object histories, so commit cannot throw or exceed session budgets.
        using OutMap = std::map<std::uint64_t, FrameObjectOutput>;
        using PtMap = std::map<std::uint64_t, PointInputData>;
        using MaskMap = std::map<std::uint64_t, std::vector<float>>;
        using FrameSet = std::unordered_set<std::uint64_t>;
        using IdxMap = std::map<std::int64_t, std::size_t>;

        std::vector<std::int64_t> result_obj_ids;
        result_obj_ids.reserve(final_num_objs);
        result_obj_ids.insert(result_obj_ids.end(), obj_ids_.begin(), obj_ids_.end());
        IdxMap::node_type new_idx_node;
        ObjectTrackState new_obj_state;
        if (is_new_obj) {
            result_obj_ids.push_back(object_id);
            obj_ids_.reserve(final_num_objs);
            objects_.reserve(final_num_objs);
            IdxMap tmp_idx;
            tmp_idx.emplace(object_id, target_idx);
            new_idx_node = tmp_idx.extract(object_id);
            if (pts.has_value())
                new_obj_state.point_inputs.emplace(frame_idx, std::move(*pts));
            else if (mask_1024.has_value())
                new_obj_state.mask_inputs.emplace(frame_idx, std::move(*mask_1024));
            if (is_init_cond) {
                new_obj_state.set_cond_output(frame_idx, std::move(prompted_out));
            } else {
                new_obj_state.non_cond_outputs.emplace(frame_idx, std::move(prompted_out));
                new_obj_state.frames_tracked.insert(frame_idx);
                new_obj_state.prompted_non_cond_frames.insert(frame_idx);
            }
        }

        PtMap::node_type dst_pt_node;
        MaskMap::node_type dst_mask_node;
        OutMap::node_type dst_out_node;
        FrameSet::node_type dst_trk_node;
        FrameSet::node_type dst_pnc_node;
        if (!is_new_obj) {
            auto& dst = objects_[target_idx];
            if (pts.has_value() && dst.point_inputs.find(frame_idx) == dst.point_inputs.end()) {
                PtMap tmp;
                tmp.emplace(frame_idx, std::move(*pts));
                dst_pt_node = tmp.extract(frame_idx);
            } else if (mask_1024.has_value() &&
                       dst.mask_inputs.find(frame_idx) == dst.mask_inputs.end()) {
                MaskMap tmp;
                tmp.emplace(frame_idx, std::move(*mask_1024));
                dst_mask_node = tmp.extract(frame_idx);
            }
            if (is_init_cond) {
                if (dst.cond_outputs.find(frame_idx) == dst.cond_outputs.end()) {
                    dst.cond_insertion_order.reserve(dst.cond_insertion_order.size() + 1U);
                    OutMap tmp;
                    tmp.emplace(frame_idx, std::move(prompted_out));
                    dst_out_node = tmp.extract(frame_idx);
                }
            } else {
                if (dst.non_cond_outputs.find(frame_idx) == dst.non_cond_outputs.end()) {
                    OutMap tmp;
                    tmp.emplace(frame_idx, std::move(prompted_out));
                    dst_out_node = tmp.extract(frame_idx);
                }
                if (dst.frames_tracked.find(frame_idx) == dst.frames_tracked.end()) {
                    dst.frames_tracked.reserve(dst.frames_tracked.size() + 1U);
                    FrameSet tmp;
                    tmp.insert(frame_idx);
                    dst_trk_node = tmp.extract(frame_idx);
                }
                if (dst.prompted_non_cond_frames.find(frame_idx) ==
                    dst.prompted_non_cond_frames.end()) {
                    dst.prompted_non_cond_frames.reserve(dst.prompted_non_cond_frames.size() + 1U);
                    FrameSet tmp;
                    tmp.insert(frame_idx);
                    dst_pnc_node = tmp.extract(frame_idx);
                }
            }
        }

        std::vector<OutMap::node_type> sib_nc_nodes(sibling_non_cond.size());
        std::vector<FrameSet::node_type> sib_trk_nodes(sibling_non_cond.size());
        for (std::size_t idx = 0; idx < sibling_non_cond.size(); ++idx) {
            if (!sibling_non_cond[idx].has_value())
                continue;
            if (objects_[idx].non_cond_outputs.find(frame_idx) ==
                objects_[idx].non_cond_outputs.end()) {
                OutMap tmp;
                tmp.emplace(frame_idx, std::move(*sibling_non_cond[idx]));
                sib_nc_nodes[idx] = tmp.extract(frame_idx);
            }
            if (objects_[idx].frames_tracked.find(frame_idx) ==
                objects_[idx].frames_tracked.end()) {
                objects_[idx].frames_tracked.reserve(objects_[idx].frames_tracked.size() + 1U);
                FrameSet tmp;
                tmp.insert(frame_idx);
                sib_trk_nodes[idx] = tmp.extract(frame_idx);
            }
        }

        internal::TrackFrameResult res;
        res.metadata.frame_index = frame_idx;
        res.metadata.height = orig_height_;
        res.metadata.width = orig_width_;
        res.metadata.object_ids = std::move(result_obj_ids);
        res.metadata.tracker_scores = std::move(all_scores);
        res.mask_kind = internal::MaskKind::Logits;
        res.masks = std::move(upscaled);

        // No-allocation commit block.
        for (std::size_t idx = 0; idx < sibling_non_cond.size(); ++idx) {
            if (!sib_nc_nodes[idx].empty()) {
                objects_[idx].non_cond_outputs.insert(std::move(sib_nc_nodes[idx]));
            } else if (sibling_non_cond[idx].has_value()) {
                objects_[idx].non_cond_outputs.find(frame_idx)->second =
                    std::move(*sibling_non_cond[idx]);
            }
            if (!sib_trk_nodes[idx].empty())
                objects_[idx].frames_tracked.insert(std::move(sib_trk_nodes[idx]));
        }
        if (is_new_obj) {
            obj_id_to_idx_.insert(std::move(new_idx_node));
            objects_.push_back(std::move(new_obj_state));
            obj_ids_.push_back(object_id);
        } else {
            auto& dst = objects_[target_idx];
            if (!dst_pt_node.empty()) {
                dst.point_inputs.insert(std::move(dst_pt_node));
                dst.mask_inputs.erase(frame_idx);
            } else if (pts.has_value()) {
                dst.point_inputs.find(frame_idx)->second = std::move(*pts);
                dst.mask_inputs.erase(frame_idx);
            } else if (!dst_mask_node.empty()) {
                dst.mask_inputs.insert(std::move(dst_mask_node));
                dst.point_inputs.erase(frame_idx);
            } else if (mask_1024.has_value()) {
                dst.mask_inputs.find(frame_idx)->second = std::move(*mask_1024);
                dst.point_inputs.erase(frame_idx);
            }
            if (is_init_cond) {
                if (!dst_out_node.empty()) {
                    dst.cond_insertion_order.push_back(frame_idx);
                    dst.cond_outputs.insert(std::move(dst_out_node));
                } else {
                    dst.cond_outputs.find(frame_idx)->second = std::move(prompted_out);
                }
            } else {
                if (!dst_out_node.empty())
                    dst.non_cond_outputs.insert(std::move(dst_out_node));
                else
                    dst.non_cond_outputs.find(frame_idx)->second = std::move(prompted_out);
                if (!dst_trk_node.empty())
                    dst.frames_tracked.insert(std::move(dst_trk_node));
                if (!dst_pnc_node.empty())
                    dst.prompted_non_cond_frames.insert(std::move(dst_pnc_node));
            }
        }
        last_frame_index_ = frame_idx;
        return res;
    }

    void validate_box(const internal::PixelBox& box) const {
        if (!std::isfinite(box.x_min) || !std::isfinite(box.y_min) || !std::isfinite(box.x_max) ||
            !std::isfinite(box.y_max) || box.x_min > box.x_max || box.y_min > box.y_max)
            throw std::invalid_argument("edgetam_video box prompt coordinates are invalid");
    }

    PointInputData normalize_points(Span<const internal::PointPrompt> pts) const {
        const float sx = static_cast<float>(runtime_.metadata().preprocess.image_size) /
                         static_cast<float>(orig_width_);
        const float sy = static_cast<float>(runtime_.metadata().preprocess.image_size) /
                         static_cast<float>(orig_height_);
        const float min_c = -2.0F * static_cast<float>(runtime_.metadata().preprocess.image_size);
        const float max_c = 3.0F * static_cast<float>(runtime_.metadata().preprocess.image_size);
        PointInputData out;
        out.coords.reserve(pts.size() * 2U);
        out.labels.reserve(pts.size());
        for (const auto& p : pts) {
            if (!std::isfinite(p.point.x) || !std::isfinite(p.point.y))
                throw std::invalid_argument(
                    "edgetam_video point prompt coordinates must be finite");
            const float px = p.point.x * sx;
            const float py = p.point.y * sy;
            if (!std::isfinite(px) || !std::isfinite(py) || px < min_c || px > max_c ||
                py < min_c || py > max_c)
                throw std::invalid_argument(
                    "edgetam_video point prompt coordinates are outside the supported domain");
            out.coords.push_back(px);
            out.coords.push_back(py);
            out.labels.push_back(p.foreground ? 1 : 0);
        }
        return out;
    }

    void evict_unrelated_vision_for_budget(std::uint64_t keep_frame, std::size_t needed_bytes,
                                           std::size_t reclaimed_bytes) {
        const std::size_t cap = runtime_.max_session_bytes();
        while (!vision_lru_.empty()) {
            const std::size_t used = current_session_bytes();
            const std::size_t net_used = used > reclaimed_bytes ? (used - reclaimed_bytes) : 0U;
            if (net_used <= cap && needed_bytes <= cap - net_used)
                break;
            auto evict_it =
                std::find_if(vision_lru_.begin(), vision_lru_.end(),
                             [keep_frame](const auto& e) { return e.first != keep_frame; });
            if (evict_it == vision_lru_.end())
                break;
            vision_lru_.erase(evict_it);
        }
    }

    const VisionFrameFeatures& get_vision_features(std::uint64_t frame_idx,
                                                   std::size_t pending_extra_bytes,
                                                   std::size_t reclaimed_bytes) {
        for (auto it = vision_lru_.begin(); it != vision_lru_.end(); ++it) {
            if (it->first == frame_idx) {
                evict_unrelated_vision_for_budget(frame_idx, pending_extra_bytes, reclaimed_bytes);
                require_session_budget(pending_extra_bytes, reclaimed_bytes);
                auto entry = std::move(*it);
                vision_lru_.erase(it);
                vision_lru_.push_back(std::move(entry));
                return vision_lru_.back().second;
            }
        }
        const std::size_t feat_bytes = vision_feature_bytes();
        const std::size_t needed = feat_bytes + pending_extra_bytes;
        if (vision_lru_.size() >= kMaxCachedVisionFrames)
            vision_lru_.pop_front();
        while (!vision_lru_.empty()) {
            const std::size_t used = current_session_bytes();
            const std::size_t net_used = used > reclaimed_bytes ? (used - reclaimed_bytes) : 0U;
            if (net_used <= runtime_.max_session_bytes() &&
                needed <= runtime_.max_session_bytes() - net_used) {
                break;
            }
            vision_lru_.pop_front();
        }
        require_session_budget(needed, reclaimed_bytes);
        internal::ImageView view{};
        if (clip_format_ == internal::ImageFormat::Float32) {
            const float* f32_ptr =
                f32_frames_data_.data() + static_cast<std::size_t>(frame_idx) * frame_rgb_elems_;
            view = {f32_ptr, frame_rgb_elems_ * sizeof(float), orig_height_, orig_width_,
                    3U,      internal::ImageFormat::Float32};
        } else {
            const std::uint8_t* rgb_ptr =
                rgb_frames_data_.data() + static_cast<std::size_t>(frame_idx) * frame_rgb_elems_;
            view = {rgb_ptr,      frame_rgb_elems_,
                    orig_height_, orig_width_,
                    3U,           internal::ImageFormat::UInt8};
        }
        const auto chw = preprocess_frame(view, runtime_.metadata().preprocess);
        auto feats = runtime_.run_vision_encoder(chw);
        vision_lru_.emplace_back(frame_idx, std::move(feats));
        return vision_lru_.back().second;
    }

    struct SelectedDecodedFrame {
        std::vector<float> low_res_mask;   // [low_res * low_res]
        std::vector<float> high_res_mask;  // [image_size * image_size]
        std::vector<float> object_pointer; // [hidden_dim]
        float object_score_logit{0.0F};
    };

    SelectedDecodedFrame select_sam_outputs(const MaskDecoderOutput& dec,
                                            bool multimask_output) const {
        const auto& meta = runtime_.metadata();
        const auto& cst = runtime_.constants();
        const std::size_t low_area = static_cast<std::size_t>(meta.low_res_mask_size) *
                                     static_cast<std::size_t>(meta.low_res_mask_size);
        const std::size_t hdim = static_cast<std::size_t>(meta.hidden_dim);

        std::size_t chosen = 0;
        if (multimask_output) {
            chosen = 1;
            for (std::int32_t m = 2; m < meta.num_mask_tokens; ++m) {
                if (dec.all_iou_scores[static_cast<std::size_t>(m)] > dec.all_iou_scores[chosen])
                    chosen = static_cast<std::size_t>(m);
            }
        } else if (meta.dynamic_multimask_via_stability) {
            std::size_t best_multi = 1;
            for (std::int32_t m = 2; m < meta.num_mask_tokens; ++m) {
                if (dec.all_iou_scores[static_cast<std::size_t>(m)] >
                    dec.all_iou_scores[best_multi])
                    best_multi = static_cast<std::size_t>(m);
            }
            const float delta = meta.dynamic_multimask_stability_delta;
            float area_i = 0.0F;
            float area_u = 0.0F;
            for (std::size_t p = 0; p < low_area; ++p) {
                const float v = dec.all_masks[p];
                if (v > delta)
                    area_i += 1.0F;
                if (v > -delta)
                    area_u += 1.0F;
            }
            const float stability = area_u > 0.0F ? (area_i / area_u) : 1.0F;
            chosen = stability >= meta.dynamic_multimask_stability_thresh ? 0U : best_multi;
        }

        SelectedDecodedFrame out;
        out.object_score_logit = dec.object_score_logit;
        const bool is_appearing = out.object_score_logit > 0.0F;
        out.low_res_mask.resize(low_area);
        if (is_appearing) {
            const float* src = dec.all_masks.data() + chosen * low_area;
            std::copy(src, src + low_area, out.low_res_mask.begin());
            out.high_res_mask = resize_float_bilinear_half_pixel(
                out.low_res_mask.data(), 1, meta.low_res_mask_size, meta.low_res_mask_size,
                meta.preprocess.image_size, meta.preprocess.image_size);
        } else {
            std::fill(out.low_res_mask.begin(), out.low_res_mask.end(), kNoObjScore);
            out.high_res_mask.assign(static_cast<std::size_t>(meta.preprocess.image_size) *
                                         static_cast<std::size_t>(meta.preprocess.image_size),
                                     kNoObjScore);
        }

        out.object_pointer.resize(hdim);
        if (is_appearing) {
            // Reference keeps mask_tokens_out[:, :, 0:1] when multimask_output is false, even when
            // _dynamic_multimask_via_stability replaces the output mask with best_multi.
            const std::size_t ptr_idx = multimask_output ? chosen : 0U;
            const float* ptr = dec.all_obj_pointers.data() + ptr_idx * hdim;
            std::copy(ptr, ptr + hdim, out.object_pointer.begin());
        } else {
            std::copy(cst.no_object_pointer.begin(), cst.no_object_pointer.end(),
                      out.object_pointer.begin());
        }
        return out;
    }

    SelectedDecodedFrame run_mask_as_output(const VisionFrameFeatures& vf,
                                            const std::vector<float>& mask_1024) {
        const auto& meta = runtime_.metadata();
        const auto& cst = runtime_.constants();
        const std::int32_t img_sz = meta.preprocess.image_size;
        const std::int32_t low_sz = meta.low_res_mask_size;
        const auto area_1024 = static_cast<std::size_t>(img_sz) * static_cast<std::size_t>(img_sz);

        std::vector<float> high_res(area_1024);
        bool any_pos = false;
        for (std::size_t i = 0; i < area_1024; ++i) {
            if (mask_1024[i] > 0.0F)
                any_pos = true;
            high_res[i] = mask_1024[i] * 20.0F - 10.0F;
        }
        auto low_res = resize_float_bilinear_aa(high_res.data(), img_sz, img_sz, low_sz, low_sz);

        const auto downsampled = conv2d_4x4_stride4(
            mask_1024.data(), img_sz, cst.mask_downsample_weight, cst.mask_downsample_bias);
        const std::vector<float> dummy_pts{0.0F, 0.0F};
        const std::vector<std::int32_t> dummy_lbls{-1};
        const auto dec = runtime_.run_mask_decoder(vf.vision_feats, vf.feat_s0, vf.feat_s1,
                                                   dummy_pts, dummy_lbls, 1, downsampled, 1.0F);
        // _single_frame_forward defaults to multimask_output=True inside _use_mask_as_output.
        auto ptr_res = select_sam_outputs(dec, /*multimask_output=*/true);

        SelectedDecodedFrame out;
        out.low_res_mask = std::move(low_res);
        out.high_res_mask = std::move(high_res);
        out.object_score_logit = any_pos ? 10.0F : -10.0F;
        if (any_pos) {
            out.object_pointer = std::move(ptr_res.object_pointer);
        } else {
            out.object_pointer = cst.no_object_pointer;
        }
        return out;
    }

    std::vector<float> prepare_memory_conditioned(const ObjectTrackState& st,
                                                  std::uint64_t frame_idx, bool is_init_cond,
                                                  const VisionFrameFeatures& vf, bool reverse) {
        const auto& meta = runtime_.metadata();
        const auto& cst = runtime_.constants();
        const std::size_t feat_plane = static_cast<std::size_t>(meta.feature_height) *
                                       static_cast<std::size_t>(meta.feature_width);
        const std::size_t hdim = static_cast<std::size_t>(meta.hidden_dim);

        if (is_init_cond) {
            std::vector<float> cond(vf.vision_feats.size());
            for (std::size_t c = 0; c < hdim; ++c) {
                const float add_v = cst.no_memory_embedding[c];
                const float* src = vf.vision_feats.data() + c * feat_plane;
                float* dst = cond.data() + c * feat_plane;
                for (std::size_t p = 0; p < feat_plane; ++p) {
                    const float sum = src[p] + add_v;
                    if (!std::isfinite(sum))
                        throw std::runtime_error(
                            "edgetam_video initial conditioning feature sum overflowed float32");
                    dst[p] = sum;
                }
            }
            return cond;
        }

        if (st.cond_outputs.empty())
            throw std::runtime_error(
                "edgetam_video conditioning outputs cannot be empty during tracking");

        const std::int32_t max_cond_allowed =
            meta.max_spatial_memory_frames - (meta.num_maskmem - 1);
        const std::int32_t cond_cap = meta.max_cond_frame_num == -1
                                          ? max_cond_allowed
                                          : std::min(meta.max_cond_frame_num, max_cond_allowed);

        // Select closest conditioning frames matching _select_closest_cond_frames
        std::vector<std::uint64_t> selected_cond_keys;
        std::unordered_set<std::uint64_t> selected_set;
        if (static_cast<std::int32_t>(st.cond_insertion_order.size()) <= cond_cap) {
            selected_cond_keys = st.cond_insertion_order;
            selected_set.insert(selected_cond_keys.begin(), selected_cond_keys.end());
        } else {
            std::optional<std::uint64_t> before;
            std::optional<std::uint64_t> after;
            for (const auto& [t, _] : st.cond_outputs) {
                if (t < frame_idx)
                    before = t;
                else if (!after.has_value())
                    after = t;
            }
            if (before.has_value()) {
                selected_cond_keys.push_back(*before);
                selected_set.insert(*before);
            }
            if (after.has_value() &&
                static_cast<std::int32_t>(selected_cond_keys.size()) < cond_cap) {
                selected_cond_keys.push_back(*after);
                selected_set.insert(*after);
            }
            std::vector<std::uint64_t> candidates;
            for (std::uint64_t t : st.cond_insertion_order) {
                if (selected_set.find(t) == selected_set.end())
                    candidates.push_back(t);
            }
            std::stable_sort(candidates.begin(), candidates.end(),
                             [frame_idx](std::uint64_t a, std::uint64_t b) {
                                 const auto da = a > frame_idx ? a - frame_idx : frame_idx - a;
                                 const auto db = b > frame_idx ? b - frame_idx : frame_idx - b;
                                 return da < db;
                             });
            for (std::uint64_t t : candidates) {
                if (static_cast<std::int32_t>(selected_cond_keys.size()) >= cond_cap)
                    break;
                selected_cond_keys.push_back(t);
                selected_set.insert(t);
            }
        }

        std::vector<std::pair<int, const FrameObjectOutput*>> mem_entries;
        for (std::uint64_t t : selected_cond_keys)
            mem_entries.emplace_back(0, &st.cond_outputs.at(t));

        for (int rel = meta.num_maskmem - 1; rel >= 1; --rel) {
            const std::int64_t prev_idx = reverse ? static_cast<std::int64_t>(frame_idx) + rel
                                                  : static_cast<std::int64_t>(frame_idx) - rel;
            if (prev_idx < 0)
                continue;
            const auto u_prev = static_cast<std::uint64_t>(prev_idx);
            const auto nc_it = st.non_cond_outputs.find(u_prev);
            if (nc_it != st.non_cond_outputs.end()) {
                mem_entries.emplace_back(rel, &nc_it->second);
            } else if (selected_set.find(u_prev) == selected_set.end()) {
                const auto c_it = st.cond_outputs.find(u_prev);
                if (c_it != st.cond_outputs.end())
                    mem_entries.emplace_back(rel, &c_it->second);
            }
        }

        const std::size_t tok_per_mem =
            static_cast<std::size_t>(meta.spatial_memory_tokens_per_frame);
        const std::size_t mdim = static_cast<std::size_t>(meta.mem_dim);
        const std::size_t mem_slice_elems = tok_per_mem * mdim;
        const auto num_mem = static_cast<std::int32_t>(mem_entries.size());
        std::vector<float> spatial_mem(static_cast<std::size_t>(num_mem) * mem_slice_elems);
        std::vector<float> spatial_mem_pos(static_cast<std::size_t>(num_mem) * mem_slice_elems);

        for (std::int32_t m = 0; m < num_mem; ++m) {
            const auto [rel_offset, out_ptr] = mem_entries[static_cast<std::size_t>(m)];
            std::copy(out_ptr->maskmem_features.begin(), out_ptr->maskmem_features.end(),
                      spatial_mem.begin() + static_cast<std::ptrdiff_t>(
                                                static_cast<std::size_t>(m) * mem_slice_elems));
            // Python: relative_temporal_offset - 1 where 0 - 1 == -1 -> index num_maskmem - 1.
            const int tpe_idx = rel_offset == 0 ? (meta.num_maskmem - 1) : (rel_offset - 1);
            const float* tpe =
                cst.memory_temporal_pos_enc.data() + static_cast<std::size_t>(tpe_idx) * mdim;
            float* dst_pos = spatial_mem_pos.data() + static_cast<std::size_t>(m) * mem_slice_elems;
            for (std::size_t tok = 0; tok < tok_per_mem; ++tok) {
                const float* base_pe = cst.maskmem_pos_enc.data() + tok * mdim;
                for (std::size_t c = 0; c < mdim; ++c) {
                    const float sum = base_pe[c] + tpe[c];
                    if (!std::isfinite(sum))
                        throw std::runtime_error(
                            "edgetam_video spatial memory positional encoding overflowed float32");
                    dst_pos[tok * mdim + c] = sum;
                }
            }
        }

        // Gather object pointers matching _get_object_pointers & _process_object_pointers
        const auto total_frames = static_cast<std::int32_t>(num_frames_);
        const std::int32_t max_ptrs_to_use =
            std::min(total_frames, meta.max_object_pointers_in_encoder);
        const int sign = reverse ? -1 : 1;
        const std::int32_t splits = meta.hidden_dim / meta.mem_dim;
        const std::int32_t max_ptr_items = meta.max_object_pointer_tokens / splits;

        std::vector<int> ptr_offsets;
        std::vector<const std::vector<float>*> ptr_vecs;
        for (std::uint64_t t : st.cond_insertion_order) {
            const bool eligible = reverse ? (t >= frame_idx) : (t <= frame_idx);
            if (!eligible)
                continue;
            if (static_cast<std::int32_t>(ptr_vecs.size()) >= max_ptr_items)
                break;
            const int diff = static_cast<int>(static_cast<std::int64_t>(frame_idx) -
                                              static_cast<std::int64_t>(t)) *
                             sign;
            ptr_offsets.push_back(diff);
            ptr_vecs.push_back(&st.cond_outputs.at(t).object_pointer);
        }
        for (int t_diff = 1; t_diff < max_ptrs_to_use; ++t_diff) {
            if (static_cast<std::int32_t>(ptr_vecs.size()) >= max_ptr_items)
                break;
            const std::int64_t ref_idx = reverse ? static_cast<std::int64_t>(frame_idx) + t_diff
                                                 : static_cast<std::int64_t>(frame_idx) - t_diff;
            if (ref_idx < 0 || ref_idx >= total_frames)
                break;
            const auto nc_it = st.non_cond_outputs.find(static_cast<std::uint64_t>(ref_idx));
            if (nc_it != st.non_cond_outputs.end()) {
                ptr_offsets.push_back(t_diff);
                ptr_vecs.push_back(&nc_it->second.object_pointer);
            }
        }

        if (ptr_vecs.empty()) {
            std::vector<float> dummy_ptr(mdim, 0.0F);
            std::vector<float> dummy_pos(mdim, 0.0F);
            return runtime_.run_memory_attention(vf.vision_feats, spatial_mem, spatial_mem_pos,
                                                 num_mem, dummy_ptr, dummy_pos, 1,
                                                 /*has_valid_ptrs=*/false);
        }

        const std::size_t num_ptrs = ptr_vecs.size();
        const auto num_ptr_tokens = static_cast<std::int32_t>(num_ptrs) * splits;
        std::vector<float> obj_ptr(static_cast<std::size_t>(num_ptr_tokens) * mdim);
        for (std::size_t p = 0; p < num_ptrs; ++p) {
            const auto& vec = *ptr_vecs[p];
            std::copy(vec.begin(), vec.end(),
                      obj_ptr.begin() + static_cast<std::ptrdiff_t>(p * hdim));
        }

        std::vector<float> obj_ptr_pos(static_cast<std::size_t>(num_ptr_tokens) * mdim, 0.0F);
        if (meta.enable_temporal_pos_encoding_for_object_pointers) {
            const float max_t_diff = static_cast<float>(std::max(max_ptrs_to_use - 1, 1));
            const auto sine = get_1d_sine_pe(ptr_offsets, max_t_diff, meta.hidden_dim);
            for (std::size_t p = 0; p < num_ptrs; ++p) {
                const float* s_row = sine.data() + p * hdim;
                std::vector<float> proj(mdim);
                for (std::size_t o = 0; o < mdim; ++o) {
                    float acc = cst.temporal_pe_proj_bias[o];
                    const float* w_row = cst.temporal_pe_proj_weight.data() + o * hdim;
                    for (std::size_t k = 0; k < hdim; ++k)
                        acc += s_row[k] * w_row[k];
                    if (!std::isfinite(acc))
                        throw std::runtime_error("edgetam_video temporal pointer positional "
                                                 "projection overflowed float32");
                    proj[o] = acc;
                }
                for (std::int32_t sp = 0; sp < splits; ++sp) {
                    std::copy(proj.begin(), proj.end(),
                              obj_ptr_pos.begin() + static_cast<std::ptrdiff_t>(
                                                        (p * static_cast<std::size_t>(splits) +
                                                         static_cast<std::size_t>(sp)) *
                                                        mdim));
                }
            }
        }

        return runtime_.run_memory_attention(vf.vision_feats, spatial_mem, spatial_mem_pos, num_mem,
                                             obj_ptr, obj_ptr_pos, num_ptr_tokens,
                                             /*has_valid_ptrs=*/true);
    }

    FrameObjectOutput run_single_object_frame(const ObjectTrackState* st, std::uint64_t frame_idx,
                                              bool is_init_cond, const PointInputData* pt_in,
                                              const std::vector<float>* mk_in, bool reverse,
                                              std::size_t pending_extra_bytes,
                                              std::size_t reclaimed_bytes) {
        if (pt_in != nullptr && mk_in != nullptr)
            throw std::invalid_argument(
                "edgetam_video point and mask inputs cannot appear simultaneously on one frame");
        const auto& meta = runtime_.metadata();
        const auto& vf = get_vision_features(frame_idx, pending_extra_bytes, reclaimed_bytes);

        SelectedDecodedFrame sam_out;
        if (mk_in != nullptr) {
            sam_out = run_mask_as_output(vf, *mk_in);
        } else {
            const auto pix_feat =
                prepare_memory_conditioned(*st, frame_idx, is_init_cond, vf, reverse);
            const std::int32_t num_pts =
                pt_in == nullptr ? 0 : static_cast<std::int32_t>(pt_in->labels.size());
            const bool multimask =
                meta.multimask_output_in_sam &&
                (is_init_cond || meta.multimask_output_for_tracking) &&
                (meta.multimask_min_pt_num <= num_pts && num_pts <= meta.multimask_max_pt_num);

            const std::vector<float> empty_pts{0.0F, 0.0F};
            const std::vector<std::int32_t> empty_lbls{-1};
            const std::vector<float> zero_mask(static_cast<std::size_t>(meta.low_res_mask_size) *
                                                   static_cast<std::size_t>(meta.low_res_mask_size),
                                               0.0F);
            const auto dec = runtime_.run_mask_decoder(
                pix_feat, vf.feat_s0, vf.feat_s1, pt_in ? pt_in->coords : empty_pts,
                pt_in ? pt_in->labels : empty_lbls, pt_in ? num_pts : 1, zero_mask, 0.0F);
            sam_out = select_sam_outputs(dec, multimask);
        }

        const float is_from_pts = (pt_in != nullptr || mk_in != nullptr) ? 1.0F : 0.0F;
        const float is_appearing = sam_out.object_score_logit > 0.0F ? 1.0F : 0.0F;
        auto maskmem = runtime_.run_memory_encoder(vf.vision_feats, sam_out.high_res_mask,
                                                   is_from_pts, is_appearing);

        FrameObjectOutput result;
        result.pred_masks = std::move(sam_out.low_res_mask);
        result.object_pointer = std::move(sam_out.object_pointer);
        result.maskmem_features = std::move(maskmem);
        result.object_score_logit = sam_out.object_score_logit;
        return result;
    }

    EdgeTamVideoRuntime& runtime_;
    std::uint32_t orig_height_{0};
    std::uint32_t orig_width_{0};
    internal::ImageFormat clip_format_{internal::ImageFormat::UInt8};
    std::size_t num_frames_{0};
    std::size_t frame_rgb_elems_{0};
    std::size_t rgb_retained_bytes_{0};
    std::vector<std::uint8_t> rgb_frames_data_;
    std::vector<float> f32_frames_data_;
    std::deque<std::pair<std::uint64_t, VisionFrameFeatures>> vision_lru_;
    std::vector<std::int64_t> obj_ids_;
    std::map<std::int64_t, std::size_t> obj_id_to_idx_;
    std::vector<ObjectTrackState> objects_;
    std::uint64_t last_frame_index_{0};
};

std::optional<internal::TrackFrameResult> EdgeTamVideoPropagation::next() {
    if (cancelled_ || emitted_ >= range_.frame_count)
        return std::nullopt;
    const bool reverse = range_.direction == internal::PropagationDirection::Backward;
    const std::uint64_t idx =
        reverse ? (range_.start_frame - emitted_) : (range_.start_frame + emitted_);
    auto step = session_.infer_frame(idx, reverse);
    ++emitted_;
    return step;
}

std::vector<float> extract_f32_output(const TensorMap& outputs, const char* name,
                                      const std::vector<std::int64_t>& expected_shape) {
    const auto it = outputs.find(name);
    if (it == outputs.end() || it->second.data == nullptr || it->second.dtype != DType::kFloat32 ||
        it->second.shape != expected_shape)
        throw std::runtime_error(std::string("edgetam_video missing or invalid engine output: ") +
                                 name);
    const auto count = it->second.numel();
    const auto* ptr = static_cast<const float*>(it->second.data);
    for (std::size_t i = 0; i < count; ++i) {
        if (!std::isfinite(ptr[i]))
            throw std::runtime_error(std::string("edgetam_video engine output is non-finite: ") +
                                     name);
    }
    return {ptr, ptr + count};
}

bool check_io_exact(const ITrtModule& m, const char* name, bool is_input, DType dtype,
                    const std::vector<std::int64_t>& shape) {
    const bool present = is_input ? m.has_input(name) : m.has_output(name);
    if (!present || m.tensor_dtype(name) != dtype)
        return false;
    return m.tensor_shape(name) == shape;
}

bool check_input_profile(const ITrtModule& m, const char* name, DType dtype,
                         const std::vector<std::int64_t>& min_s,
                         const std::vector<std::int64_t>& max_s) {
    if (!m.has_input(name) || m.tensor_dtype(name) != dtype || m.optimization_profile_count() < 1)
        return false;
    const auto p_min = m.input_profile_shape(name, 0, ProfileShapeSelector::kMin);
    const auto p_max = m.input_profile_shape(name, 0, ProfileShapeSelector::kMax);
    return p_min == min_s && p_max == max_s;
}

} // namespace

ParsedBundleMetadata parse_bundle_metadata(const std::vector<char>& runtime_json,
                                           const std::vector<char>& constants_bin) {
    const auto json = parse_strict_json(runtime_json);
    if (!json.is_object())
        bad_meta("must be a JSON object");

    RuntimeMetadata meta;
    meta.primary_task = req_string(json, "primary_task");
    if (!valid_primary_task(meta.primary_task))
        bad_meta("declares unsupported primary_task: " + meta.primary_task);
    meta.precision = req_string(json, "precision");
    if (meta.precision != "fp32" && meta.precision != "fp16")
        bad_meta("declares unsupported precision: " + meta.precision);

    meta.preprocess.image_size = req_int32(json, "image_size", 64, 4096);
    meta.preprocess.rescale_factor = req_double(json, "rescale_factor");
    meta.preprocess.mean = req_float3(json, "image_mean");
    meta.preprocess.std = req_float3(json, "image_std");
    if (!normalization_is_finite(meta.preprocess))
        bad_meta("preprocess normalization is invalid");

    meta.low_res_mask_size = req_int32(json, "low_res_mask_size", 16, 4096);
    meta.feature_height = req_int32(json, "feature_height", 4, 1024);
    meta.feature_width = req_int32(json, "feature_width", 4, 1024);
    meta.hidden_dim = req_int32(json, "hidden_dim", 32, 2048);
    meta.mem_dim = req_int32(json, "mem_dim", 16, 1024);
    meta.num_mask_tokens = req_int32(json, "num_mask_tokens", 2, 17);
    meta.num_maskmem = req_int32(json, "num_maskmem", 1, 32);
    meta.spatial_memory_tokens_per_frame =
        req_int32(json, "spatial_memory_tokens_per_frame", 1, 2048);
    meta.max_points_per_prompt = req_int32(json, "max_points_per_prompt", 2, 256);
    meta.max_spatial_memory_frames = req_int32(json, "max_spatial_memory_frames", 2, 128);
    meta.max_object_pointer_tokens = req_int32(json, "max_object_pointer_tokens", 1, 256);
    meta.max_object_pointers_in_encoder = req_int32(json, "max_object_pointers_in_encoder", 1, 64);
    meta.max_cond_frame_num = req_int32(json, "max_cond_frame_num", -1, 128);
    if (meta.max_cond_frame_num == 0 || meta.max_cond_frame_num == 1)
        bad_meta("max_cond_frame_num must be -1 or >= 2");

    meta.multimask_output_in_sam = req_bool(json, "multimask_output_in_sam");
    meta.multimask_min_pt_num = req_int32(json, "multimask_min_pt_num", 0, 256);
    meta.multimask_max_pt_num = req_int32(json, "multimask_max_pt_num", 0, 256);
    if (meta.multimask_min_pt_num > meta.multimask_max_pt_num)
        bad_meta("multimask_min_pt_num exceeds multimask_max_pt_num");
    meta.multimask_output_for_tracking = req_bool(json, "multimask_output_for_tracking");
    meta.dynamic_multimask_via_stability = req_bool(json, "dynamic_multimask_via_stability");
    meta.dynamic_multimask_stability_delta =
        req_float32(json, "dynamic_multimask_stability_delta", true);
    meta.dynamic_multimask_stability_thresh =
        req_float32(json, "dynamic_multimask_stability_thresh", true);
    meta.enable_temporal_pos_encoding_for_object_pointers =
        req_bool(json, "enable_temporal_pos_encoding_for_object_pointers");
    if (meta.enable_temporal_pos_encoding_for_object_pointers &&
        meta.max_object_pointers_in_encoder < 2)
        bad_meta("max_object_pointers_in_encoder must be >= 2 when temporal pointer encoding is "
                 "enabled");

    if (meta.hidden_dim % 8 != 0 || meta.hidden_dim % meta.mem_dim != 0 || meta.mem_dim % 2 != 0)
        bad_meta("hidden_dim and mem_dim divisibility invariants violated");
    if (meta.feature_height * 16 != meta.preprocess.image_size ||
        meta.feature_width * 16 != meta.preprocess.image_size ||
        meta.low_res_mask_size != meta.feature_height * 4)
        bad_meta("spatial feature geometry does not match image_size");
    if (meta.num_maskmem >= meta.max_spatial_memory_frames)
        bad_meta("max_spatial_memory_frames must exceed num_maskmem - 1");
    const std::int32_t max_cond_allowed = meta.max_spatial_memory_frames - (meta.num_maskmem - 1);
    if (meta.max_cond_frame_num > max_cond_allowed)
        bad_meta("max_cond_frame_num exceeds spatial memory profile capacity");
    const std::int32_t splits = meta.hidden_dim / meta.mem_dim;
    if ((max_cond_allowed + meta.max_object_pointers_in_encoder - 1) * splits >
        meta.max_object_pointer_tokens)
        bad_meta("max_object_pointer_tokens cannot hold conditioning + recent object pointers");

    const std::size_t img_sz = static_cast<std::size_t>(meta.preprocess.image_size);
    const std::size_t low_sz = static_cast<std::size_t>(meta.low_res_mask_size);
    const std::size_t fh_sz = static_cast<std::size_t>(meta.feature_height);
    const std::size_t fw_sz = static_cast<std::size_t>(meta.feature_width);
    const std::size_t hd_sz = static_cast<std::size_t>(meta.hidden_dim);
    const std::size_t md_sz = static_cast<std::size_t>(meta.mem_dim);
    const std::size_t sm_sz = static_cast<std::size_t>(meta.spatial_memory_tokens_per_frame);
    const std::size_t vis_bytes =
        (low_sz * low_sz * (hd_sz / 8U) + (fh_sz * 2U) * (fw_sz * 2U) * (hd_sz / 4U) +
         fh_sz * fw_sz * hd_sz) *
        sizeof(float);
    const std::size_t out_bytes = (low_sz * low_sz + hd_sz + sm_sz * md_sz) * sizeof(float);
    const std::size_t min_footprint =
        img_sz * img_sz * 3U + vis_bytes + img_sz * img_sz * sizeof(float) + 2U * out_bytes;
    if (min_footprint > (512ULL << 20))
        bad_meta("minimum session footprint exceeds runtime 512 MiB cap");
    const std::size_t seq_q = fh_sz * fw_sz;
    const std::size_t max_mem_seq =
        static_cast<std::size_t>(meta.max_spatial_memory_frames) * sm_sz +
        static_cast<std::size_t>(meta.max_object_pointer_tokens);
    if (seq_q * std::max(seq_q, max_mem_seq) * sizeof(float) > (1ULL << 30))
        bad_meta("attention score matrix exceeds 1 GiB workspace bound");

    const auto declared_bytes =
        static_cast<std::size_t>(req_int32(json, "constants_byte_length", 1));
    if (declared_bytes != constants_bin.size())
        bad_meta("constants_byte_length does not match constants.bin");

    const auto& offsets = req_field(json, "constants");
    if (!offsets.is_object())
        bad_meta("constants must be a JSON object");

    RuntimeConstants cst;
    std::vector<std::pair<std::size_t, std::size_t>> spans;
    cst.no_memory_embedding = read_const_slice(offsets, constants_bin, "no_memory_embedding",
                                               static_cast<std::size_t>(meta.hidden_dim), spans);
    cst.no_object_pointer = read_const_slice(offsets, constants_bin, "no_object_pointer",
                                             static_cast<std::size_t>(meta.hidden_dim), spans);
    cst.memory_temporal_pos_enc = read_const_slice(
        offsets, constants_bin, "memory_temporal_positional_encoding",
        static_cast<std::size_t>(meta.num_maskmem) * static_cast<std::size_t>(meta.mem_dim), spans);
    cst.maskmem_pos_enc =
        read_const_slice(offsets, constants_bin, "maskmem_pos_enc",
                         static_cast<std::size_t>(meta.spatial_memory_tokens_per_frame) *
                             static_cast<std::size_t>(meta.mem_dim),
                         spans);

    const auto md_w =
        read_const_slice(offsets, constants_bin, "mask_downsample_weight", 16U, spans);
    std::copy(md_w.begin(), md_w.end(), cst.mask_downsample_weight.begin());
    const auto md_b = read_const_slice(offsets, constants_bin, "mask_downsample_bias", 1U, spans);
    cst.mask_downsample_bias = md_b[0];

    std::size_t expected_keys = 6U;
    if (meta.enable_temporal_pos_encoding_for_object_pointers) {
        expected_keys = 8U;
        cst.temporal_pe_proj_weight = read_const_slice(
            offsets, constants_bin, "temporal_pe_proj_weight",
            static_cast<std::size_t>(meta.mem_dim) * static_cast<std::size_t>(meta.hidden_dim),
            spans);
        cst.temporal_pe_proj_bias =
            read_const_slice(offsets, constants_bin, "temporal_pe_proj_bias",
                             static_cast<std::size_t>(meta.mem_dim), spans);
    }
    if (offsets.size() != expected_keys)
        bad_meta("constants has unexpected entries");
    std::size_t covered = 0;
    for (const auto& [b, e] : spans)
        covered += (e - b);
    if (covered != constants_bin.size())
        bad_meta("constants.bin has unreferenced bytes");

    return {std::move(meta), std::move(cst)};
}

EdgeTamVideoRuntime::EdgeTamVideoRuntime(EngineSuite engines, RuntimeMetadata metadata,
                                         RuntimeConstants constants)
    : engines_(std::move(engines)), metadata_(std::move(metadata)),
      constants_(std::move(constants)) {
    validate_preprocess_config(metadata_.preprocess);
    validate_engines();
}

void EdgeTamVideoRuntime::validate_engines() const {
    if (!engines_.vision_encoder || !engines_.vision_encoder->ok() || !engines_.memory_attention ||
        !engines_.memory_attention->ok() || !engines_.mask_decoder ||
        !engines_.mask_decoder->ok() || !engines_.memory_encoder || !engines_.memory_encoder->ok())
        throw std::runtime_error("edgetam_video TensorRT engine suite is incomplete");

    const std::int64_t img = metadata_.preprocess.image_size;
    const std::int64_t low = metadata_.low_res_mask_size;
    const std::int64_t fh = metadata_.feature_height;
    const std::int64_t fw = metadata_.feature_width;
    const std::int64_t hd = metadata_.hidden_dim;
    const std::int64_t md = metadata_.mem_dim;
    const std::int64_t mt = metadata_.num_mask_tokens;
    const std::int64_t sm_tok = metadata_.spatial_memory_tokens_per_frame;
    const std::int64_t max_sm = metadata_.max_spatial_memory_frames;
    const std::int64_t max_ptr = metadata_.max_object_pointer_tokens;
    const std::int64_t max_pts = metadata_.max_points_per_prompt;

    const auto& ve = *engines_.vision_encoder;
    if (ve.input_info().size() != 1U || ve.output_info().size() != 3U ||
        !check_io_exact(ve, "pixel_values", true, DType::kFloat32, {1, 3, img, img}) ||
        !check_io_exact(ve, "feat_s0", false, DType::kFloat32, {1, hd / 8, low, low}) ||
        !check_io_exact(ve, "feat_s1", false, DType::kFloat32, {1, hd / 4, fh * 2, fw * 2}) ||
        !check_io_exact(ve, "vision_feats", false, DType::kFloat32, {1, hd, fh, fw}))
        throw std::runtime_error("edgetam_video vision_encoder I/O contract mismatch");

    const auto& ma = *engines_.memory_attention;
    if (ma.input_info().size() != 6U || ma.output_info().size() != 1U ||
        !check_io_exact(ma, "vision_feats", true, DType::kFloat32, {1, hd, fh, fw}) ||
        !check_input_profile(ma, "spatial_mem", DType::kFloat32, {1, 1, sm_tok, md},
                             {1, max_sm, sm_tok, md}) ||
        !check_input_profile(ma, "spatial_mem_pos", DType::kFloat32, {1, 1, sm_tok, md},
                             {1, max_sm, sm_tok, md}) ||
        !check_input_profile(ma, "obj_ptr", DType::kFloat32, {1, 1, md}, {1, max_ptr, md}) ||
        !check_input_profile(ma, "obj_ptr_pos", DType::kFloat32, {1, 1, md}, {1, max_ptr, md}) ||
        !check_input_profile(ma, "obj_ptr_mask", DType::kFloat32, {1, 1, 1, 1},
                             {1, 1, 1, max_ptr}) ||
        !check_io_exact(ma, "conditioned_feats", false, DType::kFloat32, {1, hd, fh, fw}))
        throw std::runtime_error("edgetam_video memory_attention I/O contract mismatch");

    const auto& dec = *engines_.mask_decoder;
    if (dec.input_info().size() != 7U || dec.output_info().size() != 4U ||
        !check_io_exact(dec, "image_embeddings", true, DType::kFloat32, {1, hd, fh, fw}) ||
        !check_io_exact(dec, "feat_s0", true, DType::kFloat32, {1, hd / 8, low, low}) ||
        !check_io_exact(dec, "feat_s1", true, DType::kFloat32, {1, hd / 4, fh * 2, fw * 2}) ||
        !check_input_profile(dec, "point_coords", DType::kFloat32, {1, 1, 1, 2},
                             {1, 1, max_pts, 2}) ||
        !check_input_profile(dec, "point_labels", DType::kInt32, {1, 1, 1}, {1, 1, max_pts}) ||
        !check_io_exact(dec, "mask_input", true, DType::kFloat32, {1, 1, low, low}) ||
        !check_io_exact(dec, "has_mask_input", true, DType::kFloat32, {1, 1, 1, 1}) ||
        !check_io_exact(dec, "all_masks", false, DType::kFloat32, {1, mt, low, low}) ||
        !check_io_exact(dec, "all_iou_scores", false, DType::kFloat32, {1, mt}) ||
        !check_io_exact(dec, "all_obj_pointers", false, DType::kFloat32, {1, mt, hd}) ||
        !check_io_exact(dec, "object_score_logits", false, DType::kFloat32, {1, 1}))
        throw std::runtime_error("edgetam_video mask_decoder I/O contract mismatch");

    const auto& me = *engines_.memory_encoder;
    if (me.input_info().size() != 4U || me.output_info().size() != 1U ||
        !check_io_exact(me, "vision_feats", true, DType::kFloat32, {1, hd, fh, fw}) ||
        !check_io_exact(me, "pred_masks_high_res", true, DType::kFloat32, {1, 1, img, img}) ||
        !check_io_exact(me, "is_mask_from_pts", true, DType::kFloat32, {1, 1, 1, 1}) ||
        !check_io_exact(me, "is_obj_appearing", true, DType::kFloat32, {1, 1, 1, 1}) ||
        !check_io_exact(me, "maskmem_features", false, DType::kFloat32, {1, sm_tok, md}))
        throw std::runtime_error("edgetam_video memory_encoder I/O contract mismatch");
}

VisionFrameFeatures
EdgeTamVideoRuntime::run_vision_encoder(const std::vector<float>& pixel_values) {
    const std::int64_t img = metadata_.preprocess.image_size;
    const std::int64_t low = metadata_.low_res_mask_size;
    const std::int64_t fh = metadata_.feature_height;
    const std::int64_t fw = metadata_.feature_width;
    const std::int64_t hd = metadata_.hidden_dim;

    Tensor input{const_cast<float*>(pixel_values.data()), {1, 3, img, img}, DType::kFloat32};
    const std::lock_guard<std::mutex> lock(engine_mutex_);
    const TensorMap outputs = engines_.vision_encoder->forward({{"pixel_values", input}});
    VisionFrameFeatures out;
    out.feat_s0 = extract_f32_output(outputs, "feat_s0", {1, hd / 8, low, low});
    out.feat_s1 = extract_f32_output(outputs, "feat_s1", {1, hd / 4, fh * 2, fw * 2});
    out.vision_feats = extract_f32_output(outputs, "vision_feats", {1, hd, fh, fw});
    return out;
}

std::vector<float> EdgeTamVideoRuntime::run_memory_attention(
    const std::vector<float>& vision_feats, const std::vector<float>& spatial_mem,
    const std::vector<float>& spatial_mem_pos, std::int32_t num_mem_frames,
    const std::vector<float>& obj_ptr, const std::vector<float>& obj_ptr_pos,
    std::int32_t num_ptr_tokens, bool has_valid_ptrs) {
    const std::int64_t fh = metadata_.feature_height;
    const std::int64_t fw = metadata_.feature_width;
    const std::int64_t hd = metadata_.hidden_dim;
    const std::int64_t md = metadata_.mem_dim;
    const std::int64_t sm_tok = metadata_.spatial_memory_tokens_per_frame;
    const std::int64_t m = num_mem_frames;
    const std::int64_t p = num_ptr_tokens;

    std::vector<float> ptr_mask(static_cast<std::size_t>(p),
                                has_valid_ptrs ? 0.0F : kMaskedPointerBias);

    Tensor t_vf{const_cast<float*>(vision_feats.data()), {1, hd, fh, fw}, DType::kFloat32};
    Tensor t_sm{const_cast<float*>(spatial_mem.data()), {1, m, sm_tok, md}, DType::kFloat32};
    Tensor t_smp{const_cast<float*>(spatial_mem_pos.data()), {1, m, sm_tok, md}, DType::kFloat32};
    Tensor t_op{const_cast<float*>(obj_ptr.data()), {1, p, md}, DType::kFloat32};
    Tensor t_opp{const_cast<float*>(obj_ptr_pos.data()), {1, p, md}, DType::kFloat32};
    Tensor t_opm{ptr_mask.data(), {1, 1, 1, p}, DType::kFloat32};

    const std::lock_guard<std::mutex> lock(engine_mutex_);
    const TensorMap outputs = engines_.memory_attention->forward({
        {"vision_feats", t_vf},
        {"spatial_mem", t_sm},
        {"spatial_mem_pos", t_smp},
        {"obj_ptr", t_op},
        {"obj_ptr_pos", t_opp},
        {"obj_ptr_mask", t_opm},
    });
    return extract_f32_output(outputs, "conditioned_feats", {1, hd, fh, fw});
}

MaskDecoderOutput EdgeTamVideoRuntime::run_mask_decoder(
    const std::vector<float>& image_embeddings, const std::vector<float>& feat_s0,
    const std::vector<float>& feat_s1, const std::vector<float>& point_coords,
    const std::vector<std::int32_t>& point_labels, std::int32_t num_points,
    const std::vector<float>& mask_input, float has_mask_input) {
    const std::int64_t fh = metadata_.feature_height;
    const std::int64_t fw = metadata_.feature_width;
    const std::int64_t low = metadata_.low_res_mask_size;
    const std::int64_t hd = metadata_.hidden_dim;
    const std::int64_t mt = metadata_.num_mask_tokens;
    const std::int64_t npts = num_points;

    float has_mask_val = has_mask_input;
    Tensor t_ie{const_cast<float*>(image_embeddings.data()), {1, hd, fh, fw}, DType::kFloat32};
    Tensor t_s0{const_cast<float*>(feat_s0.data()), {1, hd / 8, low, low}, DType::kFloat32};
    Tensor t_s1{const_cast<float*>(feat_s1.data()), {1, hd / 4, fh * 2, fw * 2}, DType::kFloat32};
    Tensor t_pc{const_cast<float*>(point_coords.data()), {1, 1, npts, 2}, DType::kFloat32};
    Tensor t_pl{const_cast<std::int32_t*>(point_labels.data()), {1, 1, npts}, DType::kInt32};
    Tensor t_mi{const_cast<float*>(mask_input.data()), {1, 1, low, low}, DType::kFloat32};
    Tensor t_hm{&has_mask_val, {1, 1, 1, 1}, DType::kFloat32};

    const std::lock_guard<std::mutex> lock(engine_mutex_);
    const TensorMap outputs = engines_.mask_decoder->forward({
        {"image_embeddings", t_ie},
        {"feat_s0", t_s0},
        {"feat_s1", t_s1},
        {"point_coords", t_pc},
        {"point_labels", t_pl},
        {"mask_input", t_mi},
        {"has_mask_input", t_hm},
    });
    MaskDecoderOutput out;
    out.all_masks = extract_f32_output(outputs, "all_masks", {1, mt, low, low});
    out.all_iou_scores = extract_f32_output(outputs, "all_iou_scores", {1, mt});
    out.all_obj_pointers = extract_f32_output(outputs, "all_obj_pointers", {1, mt, hd});
    const auto obj_sc = extract_f32_output(outputs, "object_score_logits", {1, 1});
    out.object_score_logit = obj_sc[0];
    return out;
}

std::vector<float>
EdgeTamVideoRuntime::run_memory_encoder(const std::vector<float>& vision_feats,
                                        const std::vector<float>& pred_masks_high_res,
                                        float is_mask_from_pts, float is_obj_appearing) {
    const std::int64_t img = metadata_.preprocess.image_size;
    const std::int64_t fh = metadata_.feature_height;
    const std::int64_t fw = metadata_.feature_width;
    const std::int64_t hd = metadata_.hidden_dim;
    const std::int64_t md = metadata_.mem_dim;
    const std::int64_t sm_tok = metadata_.spatial_memory_tokens_per_frame;

    float from_pts = is_mask_from_pts;
    float appearing = is_obj_appearing;
    Tensor t_vf{const_cast<float*>(vision_feats.data()), {1, hd, fh, fw}, DType::kFloat32};
    Tensor t_hr{const_cast<float*>(pred_masks_high_res.data()), {1, 1, img, img}, DType::kFloat32};
    Tensor t_fp{&from_pts, {1, 1, 1, 1}, DType::kFloat32};
    Tensor t_ap{&appearing, {1, 1, 1, 1}, DType::kFloat32};

    const std::lock_guard<std::mutex> lock(engine_mutex_);
    const TensorMap outputs = engines_.memory_encoder->forward({
        {"vision_feats", t_vf},
        {"pred_masks_high_res", t_hr},
        {"is_mask_from_pts", t_fp},
        {"is_obj_appearing", t_ap},
    });
    return extract_f32_output(outputs, "maskmem_features", {1, sm_tok, md});
}

internal::MaskTrackSessionStart
EdgeTamVideoRuntime::create_points_tracks(internal::VideoView clip,
                                          const internal::FrameObjectPoints& prompt,
                                          internal::ConfigView config) {
    auto session = std::make_unique<EdgeTamVideoSession>(*this, clip);
    auto initial = session->update_points(prompt, config);
    return {std::move(session), std::move(initial)};
}

internal::MaskTrackSessionStart EdgeTamVideoRuntime::create_box_tracks(
    internal::VideoView clip, const internal::FrameObjectBox& prompt, internal::ConfigView config) {
    auto session = std::make_unique<EdgeTamVideoSession>(*this, clip);
    auto initial = session->update_box(prompt, config);
    return {std::move(session), std::move(initial)};
}

internal::MaskTrackSessionStart
EdgeTamVideoRuntime::create_mask_tracks(internal::VideoView clip,
                                        const internal::FrameObjectBinaryMask& prompt,
                                        internal::ConfigView config) {
    auto session = std::make_unique<EdgeTamVideoSession>(*this, clip);
    auto initial = session->update_mask(prompt, config);
    return {std::move(session), std::move(initial)};
}

} // namespace trtmc::edgetam_video
