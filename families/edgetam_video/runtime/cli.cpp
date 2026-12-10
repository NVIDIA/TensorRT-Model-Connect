/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Family-owned CLI entry point (`trtmc edgetam_video track BUNDLE --frame ...`) executing
// through the public C++ Task SDK.

#include "trtmc/internal/cli.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <limits>
#include <memory>
#include <nlohmann/json.hpp>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <trtmc/control.hpp>
#include <trtmc/core.hpp>
#include <trtmc/tracking.hpp>
#include <unistd.h>
#include <utility>
#include <vector>

#define STB_IMAGE_IMPLEMENTATION
#include "third_party/stb/stb_image.h"

namespace {

using Json = nlohmann::json;
constexpr std::string_view kFamily = "edgetam_video";

Json parse_cli_json(const char* values_json) {
    const std::string_view raw(values_json);
    std::vector<std::set<std::string>> keys;
    return Json::parse(
        raw.begin(), raw.end(), [&keys](int, Json::parse_event_t event, Json& parsed) {
            if (event == Json::parse_event_t::object_start) {
                keys.emplace_back();
            } else if (event == Json::parse_event_t::object_end) {
                keys.pop_back();
            } else if (event == Json::parse_event_t::key &&
                       !keys.back().insert(parsed.get<std::string>()).second) {
                throw std::invalid_argument("duplicate JSON key: " + parsed.get<std::string>());
            }
            return true;
        });
}

struct DecodedRgb {
    std::vector<std::uint8_t> pixels;
    std::uint32_t height{0};
    std::uint32_t width{0};
};

constexpr std::int32_t kMaxCliImageDim = 16384;
constexpr std::size_t kMaxCliFramePixels = 64'000'000U;
constexpr std::size_t kMaxCliClipBytes = 512ULL << 20;
constexpr std::size_t kMaxEncodedImageBytes = 64ULL << 20;

struct UniqueFd {
    int fd{-1};
    UniqueFd() = default;
    explicit UniqueFd(int f) : fd(f) {}
    UniqueFd(UniqueFd&& other) noexcept : fd(std::exchange(other.fd, -1)) {}
    UniqueFd& operator=(UniqueFd&& other) noexcept {
        if (this != &other) {
            if (fd >= 0)
                ::close(fd);
            fd = std::exchange(other.fd, -1);
        }
        return *this;
    }
    UniqueFd(const UniqueFd&) = delete;
    UniqueFd& operator=(const UniqueFd&) = delete;
    ~UniqueFd() {
        if (fd >= 0)
            ::close(fd);
    }
};

std::string require_clean_path_string(const Json& val, const char* what) {
    const auto s = val.get<std::string>();
    if (s.empty() || s.find('\0') != std::string::npos)
        throw std::invalid_argument(std::string(what) + " path is empty or contains NUL");
    return s;
}

std::vector<stbi_uc> read_bounded_image_bytes(const std::string& path, const char* label) {
    UniqueFd fd(::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC));
    if (fd.fd < 0)
        throw std::invalid_argument(std::string("cannot open ") + label + ": " + path);
    struct stat st{};
    if (::fstat(fd.fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0)
        throw std::invalid_argument(std::string("invalid ") + label + " file: " + path);
    if (static_cast<std::uintmax_t>(st.st_size) > kMaxEncodedImageBytes)
        throw std::invalid_argument(std::string(label) +
                                    " file exceeds 64 MiB encoded limit: " + path);
    const auto expected = static_cast<std::size_t>(st.st_size);
    std::vector<stbi_uc> bytes(expected);
    std::size_t off = 0U;
    while (off < expected) {
        const ssize_t n = ::read(fd.fd, bytes.data() + off, expected - off);
        if (n < 0 && errno == EINTR)
            continue;
        if (n <= 0)
            throw std::invalid_argument(std::string("short read on ") + label + ": " + path);
        off += static_cast<std::size_t>(n);
    }
    char extra = 0;
    if (::read(fd.fd, &extra, 1) > 0)
        throw std::invalid_argument(std::string(label) + " grew while reading: " + path);
    return bytes;
}

std::pair<std::uint32_t, std::uint32_t> probe_image_header_mem(const std::vector<stbi_uc>& encoded,
                                                               const std::string& path,
                                                               const char* label) {
    int width = 0;
    int height = 0;
    int channels = 0;
    if (!stbi_info_from_memory(encoded.data(), static_cast<int>(encoded.size()), &width, &height,
                               &channels) ||
        width <= 0 || height <= 0)
        throw std::invalid_argument(std::string("cannot read ") + label + " header: " + path);
    if (width > kMaxCliImageDim || height > kMaxCliImageDim)
        throw std::invalid_argument(std::string(label) +
                                    " dimensions exceed runtime limit: " + path);
    const auto plane = static_cast<std::size_t>(height) * static_cast<std::size_t>(width);
    if (plane > kMaxCliFramePixels)
        throw std::invalid_argument(std::string(label) + " exceeds pixel budget: " + path);
    return {static_cast<std::uint32_t>(height), static_cast<std::uint32_t>(width)};
}

DecodedRgb decode_rgb_image_mem(const std::vector<stbi_uc>& encoded, std::uint32_t hdr_h,
                                std::uint32_t hdr_w, const std::string& path) {
    int width = 0;
    int height = 0;
    int channels = 0;
    std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> raw(
        stbi_load_from_memory(encoded.data(), static_cast<int>(encoded.size()), &width, &height,
                              &channels, 0),
        stbi_image_free);
    if (!raw || static_cast<std::uint32_t>(height) != hdr_h ||
        static_cast<std::uint32_t>(width) != hdr_w)
        throw std::invalid_argument("cannot decode image: " + path);
    const auto plane = static_cast<std::size_t>(height) * static_cast<std::size_t>(width);
    DecodedRgb out;
    out.height = static_cast<std::uint32_t>(height);
    out.width = static_cast<std::uint32_t>(width);
    out.pixels.resize(plane * 3U);
    if (channels == 1) {
        for (std::size_t i = 0; i < plane; ++i) {
            const std::uint8_t v = raw.get()[i];
            out.pixels[i * 3U] = v;
            out.pixels[i * 3U + 1U] = v;
            out.pixels[i * 3U + 2U] = v;
        }
    } else if (channels == 2) {
        for (std::size_t i = 0; i < plane; ++i) {
            const std::uint32_t gray = raw.get()[i * 2U];
            const std::uint32_t alpha = raw.get()[i * 2U + 1U];
            const auto v = static_cast<std::uint8_t>(((255U - alpha) * 255U + alpha * gray) / 255U);
            out.pixels[i * 3U] = v;
            out.pixels[i * 3U + 1U] = v;
            out.pixels[i * 3U + 2U] = v;
        }
    } else if (channels == 3) {
        std::memcpy(out.pixels.data(), raw.get(), plane * 3U);
    } else if (channels == 4) {
        bool has_alpha = false;
        for (std::size_t i = 0; i < plane; ++i) {
            if (raw.get()[i * 4U + 3U] < 255U) {
                has_alpha = true;
                break;
            }
        }
        for (std::size_t i = 0; i < plane; ++i) {
            if (!has_alpha) {
                out.pixels[i * 3U] = raw.get()[i * 4U];
                out.pixels[i * 3U + 1U] = raw.get()[i * 4U + 1U];
                out.pixels[i * 3U + 2U] = raw.get()[i * 4U + 2U];
            } else {
                const std::uint32_t alpha = raw.get()[i * 4U + 3U];
                for (std::size_t c = 0; c < 3U; ++c) {
                    const std::uint32_t src_c = raw.get()[i * 4U + c];
                    out.pixels[i * 3U + c] =
                        static_cast<std::uint8_t>(((255U - alpha) * 255U + alpha * src_c) / 255U);
                }
            }
        }
    } else {
        throw std::invalid_argument("unsupported channel count in image: " + path);
    }
    return out;
}

std::vector<std::uint8_t> decode_binary_mask(const std::string& path, std::uint32_t expected_h,
                                             std::uint32_t expected_w) {
    const auto encoded = read_bounded_image_bytes(path, "mask image");
    const auto [hdr_h, hdr_w] = probe_image_header_mem(encoded, path, "mask image");
    if (hdr_h != expected_h || hdr_w != expected_w)
        throw std::invalid_argument("mask image dimensions do not match video frames");
    const auto plane = static_cast<std::size_t>(expected_h) * static_cast<std::size_t>(expected_w);
    std::vector<std::uint8_t> mask(plane, 0U);
    int width = 0;
    int height = 0;
    int channels = 0;
    if (stbi_is_16_bit_from_memory(encoded.data(), static_cast<int>(encoded.size())) != 0) {
        std::unique_ptr<stbi_us, decltype(&stbi_image_free)> raw16(
            stbi_load_16_from_memory(encoded.data(), static_cast<int>(encoded.size()), &width,
                                     &height, &channels, 0),
            stbi_image_free);
        if (!raw16 || channels < 1 || channels > 4 ||
            static_cast<std::uint32_t>(height) != expected_h ||
            static_cast<std::uint32_t>(width) != expected_w)
            throw std::invalid_argument("cannot decode 16-bit mask image: " + path);
        const auto ch = static_cast<std::size_t>(channels);
        const std::size_t color_ch = (ch == 2U || ch == 4U) ? (ch - 1U) : ch;
        for (std::size_t i = 0; i < plane; ++i) {
            const stbi_us* px = raw16.get() + i * ch;
            if ((ch == 2U || ch == 4U) && px[ch - 1U] == 0U)
                continue;
            bool any_fg = false;
            for (std::size_t c = 0; c < color_ch; ++c) {
                if (px[c] > 0U) {
                    any_fg = true;
                    break;
                }
            }
            mask[i] = any_fg ? 1U : 0U;
        }
        return mask;
    }
    std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> raw(
        stbi_load_from_memory(encoded.data(), static_cast<int>(encoded.size()), &width, &height,
                              &channels, 0),
        stbi_image_free);
    if (!raw || channels < 1 || channels > 4 || static_cast<std::uint32_t>(height) != expected_h ||
        static_cast<std::uint32_t>(width) != expected_w)
        throw std::invalid_argument("cannot decode mask image: " + path);
    const auto ch = static_cast<std::size_t>(channels);
    const std::size_t color_ch = (ch == 2U || ch == 4U) ? (ch - 1U) : ch;
    for (std::size_t i = 0; i < plane; ++i) {
        const stbi_uc* px = raw.get() + i * ch;
        if ((ch == 2U || ch == 4U) && px[ch - 1U] == 0U)
            continue;
        bool any_fg = false;
        for (std::size_t c = 0; c < color_ch; ++c) {
            if (px[c] > 0U) {
                any_fg = true;
                break;
            }
        }
        mask[i] = any_fg ? 1U : 0U;
    }
    return mask;
}

std::vector<std::string> split_csv(const std::string& spec) {
    std::vector<std::string> parts;
    std::stringstream ss(spec);
    std::string item;
    while (std::getline(ss, item, ','))
        parts.push_back(item);
    if (!spec.empty() && spec.back() == ',')
        parts.emplace_back();
    return parts;
}

float parse_finite_float(const std::string& text, const char* what) {
    if (text.empty())
        throw std::invalid_argument(std::string("empty ") + what);
    std::size_t idx = 0;
    const float value = std::stof(text, &idx);
    if (idx != text.size() || !std::isfinite(value))
        throw std::invalid_argument(std::string("invalid ") + what + ": " + text);
    return value;
}

trtmc::PointPrompt parse_point(const std::string& spec) {
    const auto parts = split_csv(spec);
    if (parts.size() != 2U && parts.size() != 3U)
        throw std::invalid_argument("point prompt must be x,y or x,y,label: " + spec);
    const float x = parse_finite_float(parts[0], "point x");
    const float y = parse_finite_float(parts[1], "point y");
    bool fg = true;
    if (parts.size() == 3U) {
        if (parts[2] == "1")
            fg = true;
        else if (parts[2] == "0")
            fg = false;
        else
            throw std::invalid_argument("point label must be 0 or 1: " + spec);
    }
    return {{x, y}, fg};
}

trtmc::PixelBox parse_box(const std::string& spec) {
    const auto parts = split_csv(spec);
    if (parts.size() != 4U)
        throw std::invalid_argument("box prompt must be x_min,y_min,x_max,y_max: " + spec);
    return {parse_finite_float(parts[0], "box x_min"), parse_finite_float(parts[1], "box y_min"),
            parse_finite_float(parts[2], "box x_max"), parse_finite_float(parts[3], "box y_max")};
}

void stream_base64(trtmc_cli_write_v1 output, void* context, const std::uint8_t* data,
                   std::size_t len) {
    static constexpr char kAlphabet[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    constexpr std::size_t kRawChunk = 49152U; // multiple of 3 -> 65536 base64 chars
    std::string chunk;
    chunk.reserve((kRawChunk / 3U) * 4U);
    std::size_t offset = 0U;
    while (offset < len) {
        chunk.clear();
        const std::size_t rem = len - offset;
        const std::size_t take = rem >= kRawChunk ? kRawChunk : (rem >= 3U ? (rem / 3U) * 3U : rem);
        std::size_t i = 0U;
        for (; i + 3U <= take; i += 3U) {
            const std::uint32_t v = (static_cast<std::uint32_t>(data[offset + i]) << 16) |
                                    (static_cast<std::uint32_t>(data[offset + i + 1U]) << 8) |
                                    static_cast<std::uint32_t>(data[offset + i + 2U]);
            chunk.push_back(kAlphabet[(v >> 18) & 0x3FU]);
            chunk.push_back(kAlphabet[(v >> 12) & 0x3FU]);
            chunk.push_back(kAlphabet[(v >> 6) & 0x3FU]);
            chunk.push_back(kAlphabet[v & 0x3FU]);
        }
        if (i < take) {
            const std::uint32_t b0 = data[offset + i];
            const std::uint32_t b1 = (i + 1U < take) ? data[offset + i + 1U] : 0U;
            const std::uint32_t v = (b0 << 16) | (b1 << 8);
            chunk.push_back(kAlphabet[(v >> 18) & 0x3FU]);
            chunk.push_back(kAlphabet[(v >> 12) & 0x3FU]);
            chunk.push_back((i + 1U < take) ? kAlphabet[(v >> 6) & 0x3FU] : '=');
            chunk.push_back('=');
        }
        output(context, chunk.data(), chunk.size());
        offset += take;
    }
}

Json frame_view_json(const trtmc_track_frame_view_v1& frame, std::vector<float>* raw_logits_sink) {
    const auto n_obj = frame.object_ids.size;
    const auto area =
        static_cast<std::size_t>(frame.height) * static_cast<std::size_t>(frame.width);
    if (frame.element_type != TRTMC_TRACK_FLOAT32 || frame.mask_kind != TRTMC_MASK_LOGITS ||
        frame.mask_byte_size != n_obj * area * sizeof(float))
        throw std::runtime_error("unexpected track frame mask encoding");

    const auto* logits = static_cast<const float*>(frame.masks);
    if (raw_logits_sink != nullptr && n_obj * area > 0U) {
        if (n_obj * area > (kMaxCliClipBytes / sizeof(float)) - raw_logits_sink->size())
            throw std::invalid_argument("--include-logits-b64 exceeds CLI stdout memory budget");
        raw_logits_sink->insert(raw_logits_sink->end(), logits, logits + n_obj * area);
    }

    auto obj_ids = Json::array();
    auto scores = Json::array();
    auto fg_counts = Json::array();
    auto bboxes = Json::array();
    for (std::size_t o = 0; o < n_obj; ++o) {
        obj_ids.push_back(frame.object_ids.data[o]);
        scores.push_back(frame.tracker_score_count == n_obj ? frame.tracker_scores[o] : 0.0F);
        const float* mask = logits + o * area;
        std::uint64_t fg = 0;
        std::uint32_t x_min = frame.width;
        std::uint32_t y_min = frame.height;
        std::uint32_t x_max = 0;
        std::uint32_t y_max = 0;
        for (std::uint32_t y = 0; y < frame.height; ++y) {
            for (std::uint32_t x = 0; x < frame.width; ++x) {
                if (mask[static_cast<std::size_t>(y) * frame.width + x] > 0.0F) {
                    ++fg;
                    x_min = std::min(x_min, x);
                    y_min = std::min(y_min, y);
                    x_max = std::max(x_max, x);
                    y_max = std::max(y_max, y);
                }
            }
        }
        fg_counts.push_back(fg);
        if (fg > 0U)
            bboxes.push_back({x_min, y_min, x_max, y_max});
        else
            bboxes.push_back({0, 0, 0, 0});
    }
    return {
        {"frame_index", frame.frame_index},    {"object_ids", std::move(obj_ids)},
        {"tracker_scores", std::move(scores)}, {"foreground_pixels", std::move(fg_counts)},
        {"bboxes", std::move(bboxes)},
    };
}

std::int64_t require_int64_field(const Json& values, const char* key, std::int64_t fallback) {
    if (!values.contains(key))
        return fallback;
    const auto& v = values.at(key);
    if (!v.is_number_integer())
        throw std::invalid_argument(std::string(key) + " must be an integer");
    if (v.is_number_unsigned()) {
        const auto u = v.get<std::uint64_t>();
        if (u > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()))
            throw std::invalid_argument(std::string(key) + " exceeds signed 64-bit integer range");
        return static_cast<std::int64_t>(u);
    }
    return v.get<std::int64_t>();
}

// Follows the repository's native family CLI contract (see
// families/nemotron3_diarization/runtime/cli.cpp and
// tools/tests/test_architecture.py::test_family_production_does_not_hash_sources_plans_or_bundle_data):
// family CLIs delegate bundle loading directly to `trtmc::Bundle::open` / `trtmc::Model::load`
// under the caller-established TRTMC trust boundary without custom family-level bundle hashing.
void run_track_cli(const Json& values, const char* default_runtime_root, trtmc_cli_write_v1 output,
                   void* context) {
    const auto bundle = require_clean_path_string(values.at("bundle"), "bundle");
    const auto info = trtmc::Bundle::open(bundle).info();
    if (info.family != kFamily)
        throw std::invalid_argument("track command requires an edgetam_video bundle");
    constexpr std::size_t kMaxUserPointsPerPrompt =
        256U; // schema ceiling; exact bundle max_points_per_prompt enforced at session create

    const auto& frame_paths = values.at("frames");
    if (!frame_paths.is_array() || frame_paths.empty())
        throw std::invalid_argument("at least one --frame is required");
    const std::size_t num_frames = frame_paths.size();

    const std::int64_t prompt_frame_signed = require_int64_field(values, "prompt_frame", 0);
    if (prompt_frame_signed < 0 || static_cast<std::size_t>(prompt_frame_signed) >= num_frames)
        throw std::invalid_argument("--prompt-frame is outside [0, num_frames)");
    const auto prompt_frame = static_cast<std::uint64_t>(prompt_frame_signed);
    const std::int64_t object_id = require_int64_field(values, "object_id", 1);

    const bool has_points =
        values.contains("points") && values.at("points").is_array() && !values.at("points").empty();
    if (values.contains("points") && !values.at("points").is_array())
        throw std::invalid_argument("--point list must be a JSON array");
    const bool has_box = values.contains("box");
    const bool has_mask = values.contains("mask");
    if (!has_points && !has_box && !has_mask)
        throw std::invalid_argument("specify at least one of --point, --box, or --mask");
    if (has_mask && (has_points || has_box))
        throw std::invalid_argument("--mask cannot be combined with --point or --box");
    const std::size_t requested_pts =
        (has_points ? values.at("points").size() : 0U) + (has_box ? 2U : 0U);
    if (requested_pts > kMaxUserPointsPerPrompt)
        throw std::invalid_argument("prompt exceeds bundle max_points_per_prompt limit");

    std::string dir_str = "forward";
    if (values.contains("direction")) {
        if (!values.at("direction").is_string())
            throw std::invalid_argument("--direction must be 'forward' or 'backward'");
        dir_str = values.at("direction").get<std::string>();
    }
    if (dir_str != "forward" && dir_str != "backward")
        throw std::invalid_argument("--direction must be 'forward' or 'backward'");
    const auto direction = dir_str == "backward" ? trtmc::PropagationDirection::Backward
                                                 : trtmc::PropagationDirection::Forward;
    const std::int64_t start_signed =
        require_int64_field(values, "start_frame", static_cast<std::int64_t>(prompt_frame));
    if (start_signed < 0 || static_cast<std::size_t>(start_signed) >= num_frames)
        throw std::invalid_argument("--start-frame is outside [0, num_frames)");
    const auto start_frame = static_cast<std::uint64_t>(start_signed);

    const std::uint64_t max_avail = direction == trtmc::PropagationDirection::Forward
                                        ? num_frames - start_frame
                                        : start_frame + 1U;
    std::uint64_t frame_count = max_avail;
    if (values.contains("frame_count")) {
        const auto fc = require_int64_field(values, "frame_count", 0);
        if (fc <= 0 || static_cast<std::uint64_t>(fc) > max_avail)
            throw std::invalid_argument("--frame-count is invalid or exceeds clip bounds");
        frame_count = static_cast<std::uint64_t>(fc);
    }

    bool include_logits = false;
    if (values.contains("include_logits_b64")) {
        if (!values.at("include_logits_b64").is_boolean())
            throw std::invalid_argument("--include-logits-b64 must be a boolean");
        include_logits = values.at("include_logits_b64").get<bool>();
    }

    std::vector<trtmc::PointPrompt> parsed_points;
    if (has_points) {
        for (const auto& p : values.at("points")) {
            if (!p.is_string())
                throw std::invalid_argument("--point entry must be a string");
            parsed_points.push_back(parse_point(p.get<std::string>()));
        }
    }
    if (has_box && !values.at("box").is_string())
        throw std::invalid_argument("--box must be a string");
    const auto parsed_box =
        has_box ? std::optional<trtmc::PixelBox>(parse_box(values.at("box").get<std::string>()))
                : std::nullopt;

    std::vector<DecodedRgb> decoded;
    decoded.reserve(num_frames);
    std::size_t total_clip_bytes = 0U;
    for (const auto& item : frame_paths) {
        if (!item.is_string())
            throw std::invalid_argument("--frame entry must be a path string");
        const auto p = require_clean_path_string(item, "frame");
        const auto encoded = read_bounded_image_bytes(p, "frame image");
        const auto [hdr_h, hdr_w] = probe_image_header_mem(encoded, p, "frame image");
        if (!decoded.empty() && (hdr_h != decoded[0].height || hdr_w != decoded[0].width))
            throw std::invalid_argument("all --frame images must have identical dimensions");
        const std::size_t area = static_cast<std::size_t>(hdr_h) * static_cast<std::size_t>(hdr_w);
        if (include_logits && decoded.empty() &&
            frame_count > (kMaxCliClipBytes / sizeof(float)) / std::max<std::size_t>(area, 1U))
            throw std::invalid_argument("--include-logits-b64 exceeds CLI stdout memory budget");
        const std::size_t frame_bytes = area * 3U;
        if (decoded.empty() &&
            num_frames > kMaxCliClipBytes / std::max<std::size_t>(frame_bytes, 1U))
            throw std::invalid_argument("video clip exceeds runtime frame memory budget");
        if (frame_bytes > kMaxCliClipBytes - total_clip_bytes)
            throw std::invalid_argument("video clip exceeds runtime frame memory budget");
        total_clip_bytes += frame_bytes;
        decoded.push_back(decode_rgb_image_mem(encoded, hdr_h, hdr_w, p));
    }

    trtmc::VideoInput clip;
    clip.frames.reserve(decoded.size());
    for (const auto& img : decoded) {
        clip.frames.emplace_back(
            trtmc::Span<const std::uint8_t>{img.pixels.data(), img.pixels.size()}, img.height,
            img.width, 3U);
    }

    const std::uint32_t frame_h = decoded[0].height;
    const std::uint32_t frame_w = decoded[0].width;

    trtmc::LoadOptions options;
    if (values.contains("runtime_root")) {
        if (!values.at("runtime_root").is_string())
            throw std::invalid_argument("--runtime-root must be a string");
        options.runtime_root = require_clean_path_string(values.at("runtime_root"), "runtime_root");
    } else {
        options.runtime_root = std::string(default_runtime_root);
    }
    auto model = trtmc::Model::load(bundle, options);

    std::string used_task;
    auto start_session = [&]() -> trtmc::MaskTrackingStart {
        if (has_mask) {
            if (!values.at("mask").is_string())
                throw std::invalid_argument("--mask must be a path string");
            used_task = std::string(trtmc::FramesMaskToMaskTracks::kTask);
            const auto bin_mask = decode_binary_mask(
                require_clean_path_string(values.at("mask"), "mask"), frame_h, frame_w);
            return model.task<trtmc::FramesMaskToMaskTracks>().create(
                clip,
                {prompt_frame, object_id, {bin_mask.data(), bin_mask.size()}, frame_h, frame_w});
        }
        if (has_box) {
            used_task = std::string(trtmc::FramesBoxToMaskTracks::kTask);
            return model.task<trtmc::FramesBoxToMaskTracks>().create(
                clip, {prompt_frame,
                       object_id,
                       *parsed_box,
                       {parsed_points.data(), parsed_points.size()}});
        }
        used_task = std::string(trtmc::FramesPointsToMaskTracks::kTask);
        return model.task<trtmc::FramesPointsToMaskTracks>().create(
            clip, {prompt_frame,
                   object_id,
                   {parsed_points.data(), parsed_points.size()},
                   trtmc::PointUpdate::Replace});
    };

    auto started = start_session();
    clip.frames.clear();
    decoded.clear();
    decoded.shrink_to_fit();

    std::vector<float> raw_logits;
    if (include_logits) {
        raw_logits.reserve(static_cast<std::size_t>(frame_count) *
                           static_cast<std::size_t>(frame_h) * static_cast<std::size_t>(frame_w));
    }
    auto frames_json = Json::array();

    auto traversal = started.session.propagate({start_frame, frame_count, direction});
    while (auto step = traversal.next()) {
        const auto view = step->view();
        if (view.frame_count != 1U)
            throw std::runtime_error("propagation step did not yield exactly one frame");
        frames_json.push_back(
            frame_view_json(view.frames[0], include_logits ? &raw_logits : nullptr));
    }
    traversal.close();
    started.session.close();

    Json result{
        {"family", std::string(kFamily)},   {"task", used_task},
        {"frame_height", frame_h},          {"frame_width", frame_w},
        {"frames", std::move(frames_json)},
    };
    std::string serialized = result.dump();
    if (!include_logits) {
        serialized.push_back('\n');
        output(context, serialized.data(), serialized.size());
        return;
    }
    serialized.pop_back(); // replace trailing '}' with streamed logits_b64 field
    serialized.append(",\"logits_b64\":\"");
    output(context, serialized.data(), serialized.size());
    stream_base64(output, context, reinterpret_cast<const std::uint8_t*>(raw_logits.data()),
                  raw_logits.size() * sizeof(float));
    output(context, "\"}\n", 3U);
}

} // namespace

extern "C" int trtmc_family_cli_v1(const char* handler, const char* values_json,
                                   const char* default_runtime_root, void* context,
                                   trtmc_cli_write_v1 output, trtmc_cli_write_v1 error) {
    if (error == nullptr)
        return 1;
    auto fail = [&](const std::string& reason) {
        const auto msg = "Error: " + reason + '\n';
        error(context, msg.data(), msg.size());
        return 1;
    };
    try {
        if (handler == nullptr || values_json == nullptr || default_runtime_root == nullptr ||
            output == nullptr)
            return fail("incomplete CLI invocation");
        if (std::string_view(handler) != "track")
            return fail("unknown edgetam_video command: " + std::string(handler));
        run_track_cli(parse_cli_json(values_json), default_runtime_root, output, context);
        return 0;
    } catch (const std::exception& ex) {
        return fail(ex.what());
    } catch (...) {
        return fail("unknown failure");
    }
}
