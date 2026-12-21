/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/d1/runtime/media_io.h"

#include "families/d1/runtime/prompt.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>
#include <vector>
// Static and limited to PNG and JPEG: the decoder stays private to this library.
#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#define STBI_ONLY_JPEG
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#include "third_party/stb/stb_image.h"
#pragma GCC diagnostic pop

namespace trtmc::d1 {

namespace {
std::uint32_t read_be32(const stbi_uc* p) {
    return (static_cast<std::uint32_t>(p[0]) << 24U) | (static_cast<std::uint32_t>(p[1]) << 16U) |
           (static_cast<std::uint32_t>(p[2]) << 8U) | static_cast<std::uint32_t>(p[3]);
}

bool is_png_signature(const std::vector<stbi_uc>& bytes) {
    static constexpr stbi_uc kPngSig[8] = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n'};
    return bytes.size() >= 8 && std::memcmp(bytes.data(), kPngSig, 8) == 0;
}

struct PngHeader {
    std::int32_t width{0};
    std::int32_t height{0};
    int bit_depth{0};
    int color_type{0};
    int interlace{0};
    int channels{0};
};

PngHeader parse_png_header(const std::vector<stbi_uc>& bytes,
                           const std::filesystem::path& image_path) {
    if (bytes.size() < 33 || read_be32(bytes.data() + 8) != 13 ||
        std::memcmp(bytes.data() + 12, "IHDR", 4) != 0)
        throw std::invalid_argument("cannot decode d1 image (PNG or JPEG): " + image_path.string());
    const stbi_uc* ihdr = bytes.data() + 16;
    const std::uint32_t w = read_be32(ihdr);
    const std::uint32_t h = read_be32(ihdr + 4);
    if (w == 0 || h == 0 || w > static_cast<std::uint32_t>(std::numeric_limits<int>::max()) ||
        h > static_cast<std::uint32_t>(std::numeric_limits<int>::max()))
        throw std::invalid_argument("cannot decode d1 image (PNG or JPEG): " + image_path.string());
    PngHeader out;
    out.width = static_cast<std::int32_t>(w);
    out.height = static_cast<std::int32_t>(h);
    out.bit_depth = ihdr[8];
    out.color_type = ihdr[9];
    out.interlace = ihdr[12];
    switch (out.color_type) {
    case 0:
    case 3:
        out.channels = 1;
        break;
    case 2:
        out.channels = 3;
        break;
    case 4:
        out.channels = 2;
        break;
    case 6:
        out.channels = 4;
        break;
    default:
        throw std::invalid_argument("cannot decode d1 image (PNG or JPEG): " + image_path.string());
    }
    if (out.interlace != 0 && out.interlace != 1)
        throw std::invalid_argument("cannot decode d1 image (PNG or JPEG): " + image_path.string());
    if (out.bit_depth == 16 && out.color_type == 4)
        throw std::invalid_argument("unsupported 16-bit grayscale+alpha PNG: " +
                                    image_path.string());
    return out;
}

std::int64_t png_pass_bytes(std::int32_t width, std::int32_t height, int channels, int bit_depth) {
    if (width <= 0 || height <= 0)
        return 0;
    const std::int64_t bits =
        static_cast<std::int64_t>(width) * channels * static_cast<std::int64_t>(bit_depth);
    const std::int64_t row_bytes = 1 + (bits + 7) / 8;
    return static_cast<std::int64_t>(height) * row_bytes;
}

void check_png_idat_bound(const std::vector<stbi_uc>& bytes, const PngHeader& hdr,
                          const std::filesystem::path& image_path) {
    std::int64_t expected = 0;
    if (hdr.interlace == 0) {
        expected = png_pass_bytes(hdr.width, hdr.height, hdr.channels, hdr.bit_depth);
    } else {
        static constexpr std::array<std::array<int, 4>, 7> kAdam7{{
            {0, 0, 8, 8},
            {4, 0, 8, 8},
            {0, 4, 4, 8},
            {2, 0, 4, 4},
            {0, 2, 2, 4},
            {1, 0, 2, 2},
            {0, 1, 1, 2},
        }};
        for (const auto& p : kAdam7) {
            const std::int32_t pw = hdr.width > p[0] ? (hdr.width - p[0] + p[2] - 1) / p[2] : 0;
            const std::int32_t ph = hdr.height > p[1] ? (hdr.height - p[1] + p[3] - 1) / p[3] : 0;
            expected += png_pass_bytes(pw, ph, hdr.channels, hdr.bit_depth);
        }
    }
    if (expected <= 0 || expected > kMaxDecodedImageBytes ||
        expected > std::numeric_limits<int>::max())
        throw std::invalid_argument("d1 PNG scanlines exceed the decoded-byte budget: " +
                                    image_path.string());
    std::vector<char> idat;
    std::size_t pos = 8;
    while (pos + 12 <= bytes.size()) {
        const std::size_t chunk_len = read_be32(bytes.data() + pos);
        if (chunk_len > bytes.size() - pos - 12)
            throw std::invalid_argument("cannot decode d1 image (PNG or JPEG): " +
                                        image_path.string());
        const stbi_uc* type = bytes.data() + pos + 4;
        const char* data = reinterpret_cast<const char*>(bytes.data() + pos + 8);
        if (std::memcmp(type, "CgBI", 4) == 0)
            throw std::invalid_argument("cannot decode d1 image (PNG or JPEG): unsupported CgBI "
                                        "PNG chunk: " +
                                        image_path.string());
        if (std::memcmp(type, "IDAT", 4) == 0)
            idat.insert(idat.end(), data, data + chunk_len);
        pos += 12 + chunk_len;
        if (std::memcmp(type, "IEND", 4) == 0)
            break;
    }
    if (idat.empty() || idat.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::invalid_argument("cannot decode d1 image (PNG or JPEG): " + image_path.string());
    std::vector<char> inflated(static_cast<std::size_t>(expected));
    const int got = stbi_zlib_decode_buffer(inflated.data(), static_cast<int>(inflated.size()),
                                            idat.data(), static_cast<int>(idat.size()));
    if (got < 0)
        throw std::invalid_argument(
            "cannot decode d1 image (PNG or JPEG): PNG IDAT exceeds declared scanline size: " +
            image_path.string());
}

struct ScopedFd {
    int fd{-1};
    ScopedFd() = default;
    explicit ScopedFd(int value) : fd(value) {}
    ScopedFd(const ScopedFd&) = delete;
    ScopedFd& operator=(const ScopedFd&) = delete;
    ScopedFd(ScopedFd&& other) noexcept : fd(std::exchange(other.fd, -1)) {}
    ScopedFd& operator=(ScopedFd&& other) noexcept {
        if (this != &other) {
            if (fd >= 0)
                ::close(fd);
            fd = std::exchange(other.fd, -1);
        }
        return *this;
    }
    ~ScopedFd() {
        if (fd >= 0)
            ::close(fd);
    }
};

// Open a record-relative image path component-by-component via openat(..., O_NOFOLLOW) starting
// from the already-opened record directory FD so the record and every referenced image come from
// the exact same directory with no check-then-open or directory-swap TOCTOU window.
ScopedFd open_contained_image_fd(int base_dir_fd, const std::string& raw_name) {
    if (raw_name.empty() || raw_name.find('\0') != std::string::npos)
        throw std::invalid_argument("d1 image path must be a non-empty relative path");
    const std::filesystem::path rel(raw_name);
    if (rel.is_absolute())
        throw std::invalid_argument("d1 image path must be relative to the record directory: " +
                                    raw_name);
    std::vector<std::string> parts;
    for (const auto& part : rel) {
        const auto s = part.string();
        if (s.empty() || s == ".")
            continue;
        if (s == "..")
            throw std::invalid_argument("d1 image path must stay inside the record directory: " +
                                        raw_name);
        parts.push_back(s);
    }
    if (parts.empty())
        throw std::invalid_argument(
            "d1 image path must refer to a regular file inside the record directory: " + raw_name);
    int cur_fd = base_dir_fd;
    ScopedFd owned_dir;
    for (std::size_t i = 0; i + 1 < parts.size(); ++i) {
        ScopedFd next(
            ::openat(cur_fd, parts[i].c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC));
        if (next.fd < 0)
            throw std::invalid_argument("d1 image path must stay inside the record directory: " +
                                        raw_name);
        owned_dir = std::move(next);
        cur_fd = owned_dir.fd;
    }
    ScopedFd file(
        ::openat(cur_fd, parts.back().c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC));
    if (file.fd < 0)
        throw std::invalid_argument("cannot open d1 image inside record directory: " + raw_name);
    struct stat st{};
    if (::fstat(file.fd, &st) != 0 || !S_ISREG(st.st_mode))
        throw std::invalid_argument(
            "d1 image path must refer to a regular file inside the record directory: " + raw_name);
    return file;
}

std::string read_bounded_document_at(int dir_fd, const std::string& leaf,
                                     const std::filesystem::path& path) {
    if (leaf.empty() || leaf == "." || leaf == "..")
        throw std::invalid_argument("cannot read d1 record: " + path.string());
    ScopedFd fd(::openat(dir_fd, leaf.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC));
    if (fd.fd < 0)
        throw std::invalid_argument("cannot read d1 record: " + path.string());
    struct stat st{};
    if (::fstat(fd.fd, &st) != 0 || !S_ISREG(st.st_mode))
        throw std::invalid_argument("d1 record must be a regular file: " + path.string());
    std::string text;
    char chunk[65536];
    for (;;) {
        const ssize_t got = ::read(fd.fd, chunk, sizeof(chunk));
        if (got < 0) {
            if (errno == EINTR)
                continue;
            throw std::invalid_argument("cannot read d1 record: " + path.string());
        }
        if (got == 0)
            break;
        if (text.size() > kMaxDocumentBytes - static_cast<std::size_t>(got))
            throw std::invalid_argument("decision record exceeds the " +
                                        std::to_string(kMaxDocumentBytes) + "-byte document limit");
        text.append(chunk, static_cast<std::size_t>(got));
    }
    return text;
}

std::vector<stbi_uc> read_bounded_image(int fd, const std::filesystem::path& image_label,
                                        std::int64_t remaining_bytes) {
    const std::int64_t limit =
        std::min<std::int64_t>(remaining_bytes, std::numeric_limits<int>::max());
    std::vector<stbi_uc> bytes;
    char chunk[65536];
    for (;;) {
        const ssize_t got = ::read(fd, chunk, sizeof(chunk));
        if (got < 0) {
            if (errno == EINTR)
                continue;
            throw std::invalid_argument("cannot decode d1 image (PNG or JPEG): " +
                                        image_label.string());
        }
        if (got == 0)
            break;
        if (static_cast<std::int64_t>(bytes.size()) > limit - static_cast<std::int64_t>(got))
            throw std::invalid_argument("d1 images exceed the 512 MiB decoded-byte budget");
        bytes.insert(bytes.end(), reinterpret_cast<const stbi_uc*>(chunk),
                     reinterpret_cast<const stbi_uc*>(chunk) + got);
    }
    if (bytes.empty())
        throw std::invalid_argument("cannot decode d1 image (PNG or JPEG): " +
                                    image_label.string());
    return bytes;
}

StructuredDecisionRequest read(const std::filesystem::path& path, const RequestLimits* limits) {
    const std::filesystem::path parent =
        path.parent_path().empty() ? std::filesystem::path(".") : path.parent_path();
    ScopedFd record_dir(::open(parent.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC));
    if (record_dir.fd < 0)
        throw std::invalid_argument("cannot open d1 record directory: " + path.string());
    const std::string text =
        read_bounded_document_at(record_dir.fd, path.filename().string(), path);
    check_json(text);
    auto record = Json::parse(text);
    if (!record.is_object())
        throw std::invalid_argument("a decision record must be a JSON object");
    StructuredDecisionRequest request;
    if (record.contains("images")) {
        const auto& names = record["images"];
        if (!names.is_array())
            throw std::invalid_argument("images must be an array of file paths");
        // Bound the image count before opening any file descriptor. Every image emits at least 3
        // tokens (<|image_start|>, >=1 <image>, <|image_end|>) and at most 512 images can fit in
        // the 32768-token checkpoint capacity (512 * 66 > 32768).
        static constexpr std::size_t kMaxImagesPerRequest = 512;
        if (limits != nullptr &&
            static_cast<std::int64_t>(names.size()) > limits->max_sequence_length / 3)
            throw std::invalid_argument(
                "the request's images need more tokens than the bundle's sequence capacity of " +
                std::to_string(limits->max_sequence_length) + " tokens");
        if (names.size() > kMaxImagesPerRequest)
            throw std::invalid_argument("d1 request exceeds the maximum of " +
                                        std::to_string(kMaxImagesPerRequest) + " images");
        // Open, read, and close one contained image descriptor at a time into an immutable bounded
        // buffer so containment, header inspection, and decode operate on the same regular file
        // bytes without holding multiple file descriptors open.
        std::vector<std::filesystem::path> paths;
        paths.reserve(names.size());
        std::vector<std::vector<stbi_uc>> encoded;
        encoded.reserve(names.size());
        std::int64_t remaining_file_bytes = kMaxDecodedImageBytes;
        std::vector<std::pair<std::int32_t, std::int32_t>> sizes;
        sizes.reserve(names.size());
        std::vector<bool> gray16;
        gray16.reserve(names.size());
        std::vector<std::optional<PngHeader>> png_headers;
        png_headers.reserve(names.size());
        for (const auto& name : names) {
            if (!name.is_string())
                throw std::invalid_argument("images must be an array of file paths");
            const auto raw = name.get<std::string>();
            const std::filesystem::path image_path(raw);
            std::vector<stbi_uc> bytes;
            {
                ScopedFd fd = open_contained_image_fd(record_dir.fd, raw);
                bytes = read_bounded_image(fd.fd, image_path, remaining_file_bytes);
            }
            remaining_file_bytes -= static_cast<std::int64_t>(bytes.size());
            const int len = static_cast<int>(bytes.size());
            int width = 0, height = 0, channels = 0;
            if (!stbi_info_from_memory(bytes.data(), len, &width, &height, &channels))
                throw std::invalid_argument("cannot decode d1 image (PNG or JPEG): " +
                                            image_path.string());
            std::optional<PngHeader> png_hdr;
            bool is_gray16 = false;
            if (is_png_signature(bytes)) {
                png_hdr = parse_png_header(bytes, image_path);
                is_gray16 = (png_hdr->bit_depth == 16 && png_hdr->color_type == 0);
            }
            paths.push_back(image_path);
            sizes.emplace_back(height, width);
            gray16.push_back(is_gray16);
            png_headers.push_back(png_hdr);
            encoded.push_back(std::move(bytes));
        }
        if (limits != nullptr)
            check_image_sizes(sizes, *limits);
        else
            check_decoded_image_bytes(sizes);
        for (std::size_t i = 0; i < paths.size(); ++i) {
            const auto& image_path = paths[i];
            const auto& bytes = encoded[i];
            if (png_headers[i].has_value())
                check_png_idat_bound(bytes, *png_headers[i], image_path);
            const int len = static_cast<int>(bytes.size());
            ImageResult image;
            int channels = 0;
            if (gray16[i]) {
                // Pillow opens 16-bit grayscale PNGs as mode I;16 and .convert("RGB") clips
                // each sample to [0, 255] rather than shifting right by 8.
                std::unique_ptr<stbi_us, decltype(&stbi_image_free)> data16(
                    stbi_load_16_from_memory(bytes.data(), len, &image.width, &image.height,
                                             &channels, 3),
                    stbi_image_free);
                if (!data16)
                    throw std::invalid_argument("cannot decode d1 image (PNG or JPEG): " +
                                                image_path.string());
                if (image.height != sizes[i].first || image.width != sizes[i].second)
                    throw std::invalid_argument("d1 image dimensions disagreed with header: " +
                                                image_path.string());
                const std::size_t count = static_cast<std::size_t>(image.height) * image.width * 3;
                image.pixels.resize(count);
                for (std::size_t k = 0; k < count; ++k)
                    image.pixels[k] = static_cast<float>(std::min<stbi_us>(data16.get()[k], 255U));
            } else {
                std::unique_ptr<unsigned char, decltype(&stbi_image_free)> data(
                    stbi_load_from_memory(bytes.data(), len, &image.width, &image.height, &channels,
                                          3),
                    stbi_image_free);
                if (!data)
                    throw std::invalid_argument("cannot decode d1 image (PNG or JPEG): " +
                                                image_path.string());
                if (image.height != sizes[i].first || image.width != sizes[i].second)
                    throw std::invalid_argument("d1 image dimensions disagreed with header: " +
                                                image_path.string());
                image.pixels.assign(data.get(),
                                    data.get() +
                                        static_cast<std::size_t>(image.height) * image.width * 3);
            }
            request.images.push_back(std::move(image));
        }
        record.erase("images");
    }
    request.document = record.dump();
    return request;
}
} // namespace

StructuredDecisionRequest read_request(const std::filesystem::path& path) {
    return read(path, nullptr);
}

StructuredDecisionRequest read_request(const std::filesystem::path& path,
                                       const RequestLimits& limits) {
    return read(path, &limits);
}
} // namespace trtmc::d1
