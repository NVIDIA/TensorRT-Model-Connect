/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "cli/io.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <new>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#if defined(TRTMC_REQUIRE_LIBJPEG) && !defined(TRTMC_HAVE_LIBJPEG)
#error "TRTMC_REQUIRE_LIBJPEG is enabled but TRTMC_HAVE_LIBJPEG is not set"
#endif

#ifdef TRTMC_HAVE_LIBJPEG
#include <jpeglib.h>
#endif

#include <stb_image_write.h>

namespace {

std::atomic<std::size_t> g_max_allocation_bytes{0};

void record_allocation(std::size_t size) noexcept {
    std::size_t current = g_max_allocation_bytes.load(std::memory_order_relaxed);
    while (size > current && !g_max_allocation_bytes.compare_exchange_weak(
                                 current, size, std::memory_order_relaxed)) {
    }
}

#ifdef TRTMC_WRAP_MALLOC_TEST
bool g_track_heap = false;
std::size_t g_ignore_exact_output_bytes = 0;
std::size_t g_live_heap_bytes = 0;
std::size_t g_peak_heap_bytes = 0;
std::size_t g_peak_c_heap_bytes = 0;
std::size_t g_live_c_heap_bytes = 0;
struct AllocationRecord {
    void* ptr;
    std::size_t size;
    bool from_c;
};
constexpr std::size_t kMaxTrackedAllocations = 8192U;
AllocationRecord g_tracked[kMaxTrackedAllocations]{};
std::size_t g_tracked_count = 0;

void track_alloc_record(void* ptr, std::size_t size, bool from_c) noexcept {
    if (!g_track_heap || ptr == nullptr)
        return;
    if (g_ignore_exact_output_bytes > 0 && size == g_ignore_exact_output_bytes)
        return;
    g_live_heap_bytes += size;
    if (g_live_heap_bytes > g_peak_heap_bytes)
        g_peak_heap_bytes = g_live_heap_bytes;
    if (from_c) {
        g_live_c_heap_bytes += size;
        if (g_live_c_heap_bytes > g_peak_c_heap_bytes)
            g_peak_c_heap_bytes = g_live_c_heap_bytes;
    }
    if (g_tracked_count < kMaxTrackedAllocations)
        g_tracked[g_tracked_count++] = {ptr, size, from_c};
}

void track_free_record(void* ptr) noexcept {
    if (!g_track_heap || ptr == nullptr)
        return;
    for (std::size_t i = 0; i < g_tracked_count; ++i) {
        if (g_tracked[i].ptr == ptr) {
            g_live_heap_bytes -= g_tracked[i].size;
            if (g_tracked[i].from_c)
                g_live_c_heap_bytes -= g_tracked[i].size;
            g_tracked[i] = g_tracked[--g_tracked_count];
            return;
        }
    }
}

void begin_heap_tracking(std::size_t ignore_output_bytes) noexcept {
    g_tracked_count = 0;
    g_live_heap_bytes = 0;
    g_peak_heap_bytes = 0;
    g_live_c_heap_bytes = 0;
    g_peak_c_heap_bytes = 0;
    g_ignore_exact_output_bytes = ignore_output_bytes;
    g_track_heap = true;
}

std::size_t end_heap_tracking(std::size_t* c_peak = nullptr) noexcept {
    g_track_heap = false;
    g_ignore_exact_output_bytes = 0;
    g_tracked_count = 0;
    if (c_peak != nullptr)
        *c_peak = g_peak_c_heap_bytes;
    return g_peak_heap_bytes;
}
#endif

} // namespace

#ifdef TRTMC_WRAP_MALLOC_TEST
extern "C" {
void* __real_malloc(std::size_t size);
void* __real_calloc(std::size_t count, std::size_t size);
void* __real_realloc(void* ptr, std::size_t size);
void __real_free(void* ptr);

void* __wrap_malloc(std::size_t size) {
    void* ptr = __real_malloc(size);
    track_alloc_record(ptr, size, true);
    return ptr;
}

void* __wrap_calloc(std::size_t count, std::size_t size) {
    const std::size_t total = count * size;
    void* ptr = __real_calloc(count, size);
    track_alloc_record(ptr, total, true);
    return ptr;
}

void* __wrap_realloc(void* ptr, std::size_t size) {
    track_free_record(ptr);
    void* next = __real_realloc(ptr, size);
    track_alloc_record(next, size, true);
    return next;
}

void __wrap_free(void* ptr) {
    track_free_record(ptr);
    __real_free(ptr);
}
}
#endif

void* operator new(std::size_t size) {
    record_allocation(size);
    const std::size_t alloc_size = size == 0 ? 1U : size;
#ifdef TRTMC_WRAP_MALLOC_TEST
    void* pointer = __real_malloc(alloc_size);
    track_alloc_record(pointer, alloc_size, false);
#else
    void* pointer = std::malloc(alloc_size);
#endif
    if (pointer == nullptr)
        throw std::bad_alloc();
    return pointer;
}

void operator delete(void* pointer) noexcept {
#ifdef TRTMC_WRAP_MALLOC_TEST
    track_free_record(pointer);
    __real_free(pointer);
#else
    std::free(pointer);
#endif
}
void operator delete(void* pointer, std::size_t) noexcept {
    operator delete(pointer);
}

namespace fs = std::filesystem;

namespace {

template <typename Fn>
bool throws_invalid_argument(Fn&& fn, std::string_view expected_substring) {
    try {
        fn();
    } catch (const std::invalid_argument& error) {
        return std::string_view(error.what()).find(expected_substring) != std::string_view::npos;
    }
    return false;
}

#ifdef TRTMC_HAVE_LIBJPEG
void write_synthetic_jpeg(const fs::path& path, unsigned width, unsigned height, bool progressive,
                          bool subsampling_444 = false) {
    std::FILE* file = std::fopen(path.c_str(), "wb");
    if (file == nullptr)
        throw std::runtime_error("failed to open output JPEG: " + path.string());
    jpeg_compress_struct cinfo{};
    jpeg_error_mgr jerr{};
    cinfo.err = jpeg_std_error(&jerr);
    jpeg_create_compress(&cinfo);
    jpeg_stdio_dest(&cinfo, file);
    cinfo.image_width = width;
    cinfo.image_height = height;
    cinfo.input_components = 3;
    cinfo.in_color_space = JCS_RGB;
    jpeg_set_defaults(&cinfo);
    if (subsampling_444) {
        cinfo.comp_info[0].h_samp_factor = 1;
        cinfo.comp_info[0].v_samp_factor = 1;
    }
    jpeg_set_quality(&cinfo, 85, TRUE);
    if (progressive)
        jpeg_simple_progression(&cinfo);
    jpeg_start_compress(&cinfo, TRUE);
    std::vector<JSAMPLE> row(static_cast<std::size_t>(width) * 3U, 96);
    JSAMPROW row_pointer = row.data();
    while (cinfo.next_scanline < cinfo.image_height)
        jpeg_write_scanlines(&cinfo, &row_pointer, 1);
    jpeg_finish_compress(&cinfo);
    jpeg_destroy_compress(&cinfo);
    std::fclose(file);
}
#endif

} // namespace

int main(int argc, char** argv) {
    if (argc != 2)
        return 2;
    int failures = 0;
    const auto check = [&](bool condition, const std::string& message) {
        if (!condition) {
            std::cerr << message << '\n';
            ++failures;
        }
    };
    const fs::path fixtures(argv[1]);
    // extraneous-bytes.jpg makes libjpeg warn; Pillow still decodes it.
    for (const auto* name : {"rgb-444", "rgb-422", "rgb-440", "rgb-420", "progressive-420",
                             "grayscale", "extraneous-bytes"}) {
        const auto actual =
            trtmc::cli::io::read_image((fixtures / (std::string(name) + ".jpg")).string());
        const auto golden =
            trtmc::cli::io::read_image((fixtures / (std::string(name) + ".png")).string());
        check(actual.width == 37 && actual.height == 29 && golden.width == 37 &&
                  golden.height == 29,
              std::string(name) + ": original dimensions must be preserved");
        check(!actual.empty(), std::string(name) + ": JPEG must decode");
#ifdef TRTMC_HAVE_LIBJPEG
        check(actual.pixels == golden.pixels,
              std::string(name) + ": decoded RGB must exactly match Pillow");
#endif
    }
    check(trtmc::cli::io::read_image((fixtures / "missing.jpg").string()).empty(),
          "missing input must return an empty image");

    // The decoder is selected by content, not by a filename extension. Use a
    // unique directory so separate test processes cannot overwrite it.
    const auto temporary =
        fs::temp_directory_path() /
        ("trtmc-jpeg-" +
         std::to_string(fs::file_time_type::clock::now().time_since_epoch().count()));
    fs::create_directory(temporary);
    fs::copy_file(fixtures / "rgb-420.jpg", temporary / "input.bin");
    const auto extensionless = trtmc::cli::io::read_image((temporary / "input.bin").string());
    check(extensionless.width == 37 && extensionless.height == 29 && !extensionless.empty(),
          "JPEG decoding must not depend on the extension");
#ifdef TRTMC_HAVE_LIBJPEG
    check(extensionless.pixels ==
              trtmc::cli::io::read_image((fixtures / "rgb-420.png").string()).pixels,
          "extensionless JPEG must match Pillow");
#endif

    // Verify dimension, pixel-limit, and allocation-budget contracts on JPEG.
    const std::string rgb420 = (fixtures / "rgb-420.jpg").string();
    check(!trtmc::cli::io::read_image(rgb420, 29, 37, 37U * 29U, 1024U * 1024U).empty(),
          "in-budget JPEG matching expected dimensions must decode");
    check(throws_invalid_argument([&] { (void)trtmc::cli::io::read_image(rgb420, 28, 37); },
                                  "model profile"),
          "JPEG with mismatched expected height must be rejected");
    check(throws_invalid_argument([&] { (void)trtmc::cli::io::read_image(rgb420, 29, 36); },
                                  "model profile"),
          "JPEG with mismatched expected width must be rejected");
    check(throws_invalid_argument(
              [&] { (void)trtmc::cli::io::read_image(rgb420, 0, 0, 37U * 29U - 1U); },
              "decoded pixel limit"),
          "JPEG above decoded pixel limit must be rejected");
    check(throws_invalid_argument([&] { (void)trtmc::cli::io::read_image(rgb420, 0, 0, 0, 1); },
                                  "decoder allocation budget"),
          "JPEG exceeding decoder allocation budget must be rejected");
    check(throws_invalid_argument(
              [&] { (void)trtmc::cli::io::read_image(rgb420, 0, 0, 0, 37U * 29U * 3U); },
              "decoder allocation budget"),
          "baseline JPEG workspace must count toward decoder allocation budget");
    check(throws_invalid_argument(
              [&] {
                  (void)trtmc::cli::io::read_image((fixtures / "progressive-420.jpg").string(), 0,
                                                   0, 0, 37U * 29U * 3U);
              },
              "decoder allocation budget"),
          "progressive JPEG coefficient buffers must count toward decoder allocation budget");

#ifdef TRTMC_HAVE_LIBJPEG
    {
        const auto tiny_path = temporary / "tiny-1x1.jpg";
        write_synthetic_jpeg(tiny_path, 1, 1, false);
        const auto tiny = trtmc::cli::io::read_image(tiny_path.string());
        check(tiny.width == 1 && tiny.height == 1 && !tiny.empty(), "1x1 JPEG must decode");
        check(throws_invalid_argument(
                  [&] { (void)trtmc::cli::io::read_image(tiny_path.string(), 0, 0, 0, 3); },
                  "decoder allocation budget"),
              "1x1 baseline JPEG must enforce budget on decoder workspace");
    }
    {
        // Backing libjpeg pool slabs (including pre-hook initialization and
        // JPOOL_IMAGE slop) exceed 25,000 bytes for rgb-420.jpg; verify the
        // budget rejects 25,000 bytes and never overruns when decoding succeeds.
        check(throws_invalid_argument(
                  [&] { (void)trtmc::cli::io::read_image(rgb420, 0, 0, 0, 25000U); },
                  "decoder allocation budget"),
              "rgb-420.jpg must reject a 25,000-byte budget below backing libjpeg pool usage");
#ifdef TRTMC_WRAP_MALLOC_TEST
        // Undersized budgets must reject before creating the libjpeg decoder.
        {
            begin_heap_tracking(0U);
            const bool rejected = throws_invalid_argument(
                [&] { (void)trtmc::cli::io::read_image(rgb420, 0, 0, 0, 1U); },
                "decoder allocation budget");
            std::size_t c_peak = 0U;
            const std::size_t heap_peak = end_heap_tracking(&c_peak);
            check(rejected && c_peak == 0U && heap_peak < 512U,
                  "1-byte budget must reject JPEG before allocating libjpeg heap");
        }
        const std::size_t output_float_bytes = 37U * 29U * 3U * sizeof(float);
        for (const std::string& sample : {rgb420, (fixtures / "progressive-420.jpg").string()}) {
            bool saw_success = false;
            for (std::size_t budget = 24000U; budget <= 48000U; budget += 2000U) {
                begin_heap_tracking(output_float_bytes);
                bool decoded_ok = false;
                try {
                    const auto img = trtmc::cli::io::read_image(sample, 0, 0, 0, budget);
                    decoded_ok = !img.empty();
                } catch (const std::invalid_argument&) {
                    decoded_ok = false;
                }
                const std::size_t peak = end_heap_tracking();
                check(peak <= budget, "actual decoder heap peak must not exceed max_decode_bytes");
                if (decoded_ok)
                    saw_success = true;
            }
            check(saw_success, "sample JPEG must decode within 48 KiB budget");
        }
        {
            // Multi-slab JPOOL_IMAGE regression: a 1x12000 progressive 4:4:4
            // JPEG triggers multiple extra JPOOL_IMAGE slabs (5,000 B slop each)
            // and must never overrun max_decode_bytes on tight budgets.
            const auto tall_prog = temporary / "progressive-1x12000-444.jpg";
            write_synthetic_jpeg(tall_prog, 1, 12000, true, true);
            const std::size_t tall_output_bytes = 1U * 12000U * 3U * sizeof(float);
            bool saw_success = false;
            for (const std::size_t budget :
                 {std::size_t{660000U}, std::size_t{680000U}, std::size_t{683432U},
                  std::size_t{690000U}, std::size_t{700000U}, std::size_t{720000U},
                  std::size_t{740000U}}) {
                begin_heap_tracking(tall_output_bytes);
                bool decoded_ok = false;
                try {
                    const auto img =
                        trtmc::cli::io::read_image(tall_prog.string(), 0, 0, 0, budget);
                    decoded_ok = img.width == 1 && img.height == 12000 && !img.empty();
                } catch (const std::invalid_argument&) {
                    decoded_ok = false;
                }
                const std::size_t peak = end_heap_tracking();
                check(peak <= budget,
                      "1x12000 progressive 4:4:4 decoder heap peak must not exceed budget");
                if (decoded_ok)
                    saw_success = true;
            }
            check(saw_success,
                  "1x12000 progressive 4:4:4 JPEG must decode within 740,000 B budget");
        }
#endif
    }
    {
        // Tight progressive budget: 128x128 progressive 4:2:0 fits inside 128 KiB
        // once header allocations are not subtracted twice from max_memory_to_use.
        const auto prog_128 = temporary / "progressive-128x128-420.jpg";
        write_synthetic_jpeg(prog_128, 128, 128, true);
        const auto decoded = trtmc::cli::io::read_image(prog_128.string(), 0, 0, 0, 128U * 1024U);
        check(decoded.width == 128 && decoded.height == 128 && !decoded.empty(),
              "128x128 progressive 4:2:0 JPEG must fit in 128 KiB decode budget");
    }
    {
        // A valid 2560x1600 progressive 4:2:0 JPEG must fit within the 32 MiB
        // conditioning-image budget (sdk_video.cpp) because chroma planes are
        // subsampled, while rejecting a budget that only covers nominal pixels.
        const auto large_prog = temporary / "progressive-2560x1600-420.jpg";
        write_synthetic_jpeg(large_prog, 2560, 1600, true);
        const auto decoded = trtmc::cli::io::read_image(large_prog.string(), 0, 0,
                                                        16U * 1024U * 1024U, 32U * 1024U * 1024U);
        check(decoded.width == 2560 && decoded.height == 1600 && !decoded.empty(),
              "2560x1600 progressive 4:2:0 JPEG must fit in 32 MiB decode budget");
        check(throws_invalid_argument(
                  [&] {
                      (void)trtmc::cli::io::read_image(large_prog.string(), 0, 0,
                                                       16U * 1024U * 1024U,
                                                       2560U * 1600U * 3U + 64U * 1024U);
                  },
                  "decoder allocation budget"),
              "2560x1600 progressive JPEG exceeding budget with coeff planes must be rejected");
    }
    std::ifstream source(fixtures / "rgb-420.jpg", std::ios::binary);
    const std::vector<char> bytes{std::istreambuf_iterator<char>(source), {}};
    for (const auto size : {std::size_t{2}, bytes.size() / 2, bytes.size() - 2}) {
        const auto path = temporary / ("truncated-" + std::to_string(size) + ".jpg");
        {
            std::ofstream output(path, std::ios::binary);
            output.write(bytes.data(), static_cast<std::streamsize>(size));
        }
        check(trtmc::cli::io::read_image(path.string()).empty(),
              "truncated JPEG must not be accepted with partial pixels");
    }
    // Truncating entropy data while preserving the trailing FF D9 EOI marker
    // triggers JWRN_HIT_MARKER rather than JWRN_JPEG_EOF and must also fail.
    {
        const auto path = temporary / "truncated-keep-eoi.jpg";
        std::ofstream output(path, std::ios::binary);
        output.write(bytes.data(), static_cast<std::streamsize>(bytes.size() - 102));
        output.write(bytes.data() + static_cast<std::ptrdiff_t>(bytes.size() - 2), 2);
        output.close();
        check(trtmc::cli::io::read_image(path.string()).empty(),
              "EOI-preserving truncated JPEG entropy scan must not be accepted");
    }
    {
        // A JPEG declaring 8192x8192 dimensions without a DQT quantization
        // table fails during jpeg_start_decompress() and must return empty
        // without allocating the 768 MiB float output image.
        const auto missing_dqt = temporary / "missing-dqt-8192x8192.jpg";
        std::ofstream output(missing_dqt, std::ios::binary);
        const unsigned char bytes_no_dqt[] = {
            0xff, 0xd8,                                                 // SOI
            0xff, 0xc0, 0x00, 0x11, 0x08, 0x20, 0x00, 0x20, 0x00, 0x03, // SOF0 8192x8192
            0x01, 0x22, 0x00, 0x02, 0x11, 0x00, 0x03, 0x11, 0x00,       // 3 components, DQT 0
            0xff, 0xda, 0x00, 0x0c, 0x03, 0x01, 0x00, 0x02, 0x00, 0x03,
            0x00, 0x00, 0x3f, 0x00, 0xff, 0xd9, // EOI
        };
        output.write(reinterpret_cast<const char*>(bytes_no_dqt), sizeof(bytes_no_dqt));
        output.close();
        g_max_allocation_bytes.store(0, std::memory_order_relaxed);
        check(trtmc::cli::io::read_image(missing_dqt.string()).empty(),
              "large JPEG missing quantization table must fail before output allocation");
        check(g_max_allocation_bytes.load(std::memory_order_relaxed) < 1024U * 1024U,
              "missing-DQT 8192x8192 JPEG must not allocate the float output buffer");
    }
    // Truncated baseline JPEGs with huge SOF0 dimensions (both above and below
    // stb_image's INT_MAX RGB ceiling) must return empty without allocating
    // gigabytes for the output image.
    for (const unsigned dim : {8192U, 65000U}) {
        std::vector<unsigned char> patched(bytes.begin(), bytes.end());
        std::size_t sof = patched.size();
        for (std::size_t i = 0; i + 9 < patched.size(); ++i) {
            if (patched[i] == 0xff && patched[i + 1] == 0xc0) {
                sof = i;
                break;
            }
        }
        check(sof < patched.size(), "rgb-420.jpg fixture must contain SOF0 marker");
        patched[sof + 5] = static_cast<unsigned char>((dim >> 8U) & 0xffU);
        patched[sof + 6] = static_cast<unsigned char>(dim & 0xffU);
        patched[sof + 7] = static_cast<unsigned char>((dim >> 8U) & 0xffU);
        patched[sof + 8] = static_cast<unsigned char>(dim & 0xffU);
        const auto oversized = temporary / ("oversized-" + std::to_string(dim) + ".jpg");
        {
            std::ofstream output(oversized, std::ios::binary);
            output.write(reinterpret_cast<const char*>(patched.data()),
                         static_cast<std::streamsize>(patched.size()));
        }
        g_max_allocation_bytes.store(0, std::memory_order_relaxed);
        check(trtmc::cli::io::read_image(oversized.string()).empty(),
              "oversized truncated baseline JPEG must return empty");
        check(g_max_allocation_bytes.load(std::memory_order_relaxed) < 1024U * 1024U,
              "oversized truncated baseline JPEG must not allocate the full output buffer");
    }
    {
        // A truncated 8192x8192 progressive JPEG must abort immediately on the
        // first truncation warning instead of preloading discarded scans or
        // allocating the float output buffer.
        std::ifstream prog_source(fixtures / "progressive-420.jpg", std::ios::binary);
        std::vector<unsigned char> patched{std::istreambuf_iterator<char>(prog_source), {}};
        std::size_t sof2 = patched.size();
        for (std::size_t i = 0; i + 9 < patched.size(); ++i) {
            if (patched[i] == 0xff && patched[i + 1] == 0xc2) {
                sof2 = i;
                break;
            }
        }
        check(sof2 < patched.size(), "progressive-420.jpg fixture must contain SOF2 marker");
        patched[sof2 + 5] = 0x20;
        patched[sof2 + 6] = 0x00;
        patched[sof2 + 7] = 0x20;
        patched[sof2 + 8] = 0x00;
        const auto prog_truncated = temporary / "oversized-progressive-8192.jpg";
        {
            std::ofstream output(prog_truncated, std::ios::binary);
            output.write(reinterpret_cast<const char*>(patched.data()),
                         static_cast<std::streamsize>(patched.size()));
        }
        g_max_allocation_bytes.store(0, std::memory_order_relaxed);
        check(trtmc::cli::io::read_image(prog_truncated.string()).empty(),
              "oversized truncated progressive JPEG must return empty");
        check(g_max_allocation_bytes.load(std::memory_order_relaxed) < 1024U * 1024U,
              "oversized truncated progressive JPEG must not allocate the float output buffer");
    }
#endif
    {
        // JPEGs with a side beyond libjpeg's 65,500-pixel JPEG_MAX_DIMENSION
        // limit fall back to stb_image while preserving shape and budget checks.
        const auto wide_path = temporary / "wide-65535x2.jpg";
        const std::vector<unsigned char> wide_pixels(65535U * 2U * 3U, 123U);
        check(stbi_write_jpg(wide_path.string().c_str(), 65535, 2, 3, wide_pixels.data(), 85) != 0,
              "65535x2 baseline JPEG fixture must write cleanly");
        const auto wide = trtmc::cli::io::read_image(wide_path.string());
        check(wide.width == 65535 && wide.height == 2 && wide.pixels.size() == 65535U * 2U * 3U,
              "65535x2 baseline JPEG must decode via stb_image fallback");
        check(throws_invalid_argument(
                  [&] { (void)trtmc::cli::io::read_image(wide_path.string(), 2, 65534); },
                  "model profile"),
              "65535x2 JPEG fallback must preserve expected dimension checks");
        check(throws_invalid_argument(
                  [&] {
                      (void)trtmc::cli::io::read_image(wide_path.string(), 0, 0, 65535U * 2U - 1U);
                  },
                  "decoded pixel limit"),
              "65535x2 JPEG fallback must preserve decoded pixel limit");
        check(throws_invalid_argument(
                  [&] { (void)trtmc::cli::io::read_image(wide_path.string(), 0, 0, 0, 10000U); },
                  "decoder allocation budget"),
              "65535x2 JPEG fallback must preserve decoder allocation budget");
    }
    {
        std::ofstream corrupt(temporary / "corrupt.jpg", std::ios::binary);
        const unsigned char invalid[] = {0xff, 0xd8, 0xff, 0xd9};
        corrupt.write(reinterpret_cast<const char*>(invalid), sizeof(invalid));
    }
    check(trtmc::cli::io::read_image((temporary / "corrupt.jpg").string()).empty(),
          "invalid JPEG header must return an empty image");
    // A bad decode must not poison another independent decoder instance.
    check(!trtmc::cli::io::read_image(rgb420).empty(),
          "valid input must still decode after an invalid JPEG");
    fs::remove_all(temporary);
    return failures == 0 ? 0 : 1;
}
