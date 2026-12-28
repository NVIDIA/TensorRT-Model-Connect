/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "cli/io.h"

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <list>
#include <new>
#include <utility>

namespace {
class ImageDecodeBudget;
thread_local ImageDecodeBudget* active_decode_budget = nullptr;

class ImageDecodeBudget {
  public:
    explicit ImageDecodeBudget(std::size_t bytes)
        : previous_(std::exchange(active_decode_budget, bytes == 0 ? nullptr : this)),
          remaining_(bytes) {}
    ~ImageDecodeBudget() {
        active_decode_budget = previous_;
        for (void* memory : allocations_)
            std::free(memory);
    }

    void* allocate(std::size_t bytes) {
        if (!charge(bytes))
            return nullptr;
        void* memory = std::malloc(bytes);
        if (memory) {
            try {
                allocations_.push_back(memory);
            } catch (const std::bad_alloc&) {
                std::free(memory);
                return nullptr;
            }
        }
        return memory;
    }

    void* reallocate(void* memory, std::size_t bytes) {
        if (!memory)
            return allocate(bytes);
        if (bytes == 0) {
            forget(memory);
            std::free(memory);
            return nullptr;
        }
        if (!charge(bytes))
            return nullptr;
        const auto entry = std::find(allocations_.begin(), allocations_.end(), memory);
        void* resized = std::realloc(memory, bytes);
        if (resized && entry != allocations_.end())
            *entry = resized;
        return resized;
    }

    void forget(void* memory) { allocations_.remove(memory); }
    bool exhausted() const { return exhausted_; }

  private:
    bool charge(std::size_t bytes) {
        if (bytes > remaining_) {
            exhausted_ = true;
            return false;
        }
        remaining_ -= bytes;
        return true;
    }

    ImageDecodeBudget* previous_;
    std::size_t remaining_;
    bool exhausted_ = false;
    std::list<void*> allocations_;
};

void* allocate_image_bytes(std::size_t bytes) {
    return active_decode_budget ? active_decode_budget->allocate(bytes) : std::malloc(bytes);
}

void* reallocate_image_bytes(void* memory, std::size_t bytes) {
    // Charge the complete request because realloc may allocate a new buffer.
    return active_decode_budget ? active_decode_budget->reallocate(memory, bytes)
                                : std::realloc(memory, bytes);
}

void free_image_bytes(void* memory) {
    if (active_decode_budget)
        active_decode_budget->forget(memory);
    std::free(memory);
}
} // namespace

#define STBI_MALLOC(size) allocate_image_bytes(size)
#define STBI_REALLOC(memory, size) reallocate_image_bytes(memory, size)
#define STBI_FREE(memory) free_image_bytes(memory)
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#include <cmath>
#include <csetjmp>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef TRTMC_HAVE_LIBJPEG
// <cstdio> defines FILE and <jpeglib.h> defines JPEG_LIB_VERSION before <jerror.h>.
// clang-format off
#include <jpeglib.h>
#include <jerror.h>
// clang-format on
static_assert(BITS_IN_JSAMPLE == 8 && sizeof(JSAMPLE) == 1,
              "trtmc_media_io requires an 8-bit libjpeg JSAMPLE");
#endif

namespace trtmc::cli::io {
namespace {

void validate_audio_count(const AudioResult& audio) {
    // num_samples counts total scalar samples; zero means unspecified. The
    // interleaved writer validates the rest of the format.
    if (audio.num_samples < 0 ||
        (audio.num_samples != 0 &&
         static_cast<std::size_t>(audio.num_samples) != audio.samples.size()))
        throw std::runtime_error("write_wav: sample count does not match buffer");
}

void validate_wav(Span<const float> samples, std::int32_t sample_rate, std::int32_t channels) {
    if (samples.empty())
        throw std::runtime_error("write_wav: empty audio");
    if (samples.data() == nullptr || sample_rate <= 0 || channels <= 0 ||
        channels > std::numeric_limits<std::uint16_t>::max() / 4 ||
        samples.size() % static_cast<std::size_t>(channels) != 0)
        throw std::runtime_error("write_wav: invalid audio format or incomplete sample frame");
    if (samples.size() > (std::numeric_limits<std::uint32_t>::max() - 36ULL) / sizeof(float) ||
        static_cast<std::uint64_t>(sample_rate) * channels * sizeof(float) >
            std::numeric_limits<std::uint32_t>::max())
        throw std::runtime_error("write_wav: audio exceeds RIFF size limits");
}
} // namespace

void write_wav(const AudioResult& audio, const std::string& path) {
    validate_audio_count(audio);
    write_wav_interleaved({audio.samples.data(), audio.samples.size()}, audio.sample_rate,
                          audio.num_channels, path);
}

void write_wav(const AudioResult& audio, std::ostream& output) {
    validate_audio_count(audio);
    write_wav_interleaved({audio.samples.data(), audio.samples.size()}, audio.sample_rate,
                          audio.num_channels, output);
}

void write_wav_interleaved(Span<const float> samples, std::int32_t sample_rate,
                           std::int32_t channels, const std::string& path) {
    validate_wav(samples, sample_rate, channels);
    std::ofstream output(path, std::ios::binary);
    if (!output)
        throw std::runtime_error("write_wav: cannot open " + path);
    write_wav_interleaved(samples, sample_rate, channels, output);
    output.close();
    if (!output)
        throw std::runtime_error("write_wav: failed to write " + path);
}

void write_wav_interleaved(Span<const float> samples, std::int32_t sample_rate,
                           std::int32_t channels, std::ostream& output) {
    validate_wav(samples, sample_rate, channels);
    const auto num_channels = static_cast<std::uint16_t>(channels);
    const std::uint16_t bits_per_sample = 32;
    const auto byte_rate = static_cast<std::uint32_t>(static_cast<std::uint64_t>(sample_rate) *
                                                      channels * sizeof(float));
    const auto block_align = static_cast<std::uint16_t>(channels * sizeof(float));
    const auto data_size = static_cast<std::uint32_t>(samples.size() * sizeof(float));
    const std::uint32_t chunk_size = 36 + data_size;
    const std::uint32_t format_size = 16;
    const std::uint16_t audio_format = 3;

    output.write("RIFF", 4);
    output.write(reinterpret_cast<const char*>(&chunk_size), 4);
    output.write("WAVEfmt ", 8);
    output.write(reinterpret_cast<const char*>(&format_size), 4);
    output.write(reinterpret_cast<const char*>(&audio_format), 2);
    output.write(reinterpret_cast<const char*>(&num_channels), 2);
    output.write(reinterpret_cast<const char*>(&sample_rate), 4);
    output.write(reinterpret_cast<const char*>(&byte_rate), 4);
    output.write(reinterpret_cast<const char*>(&block_align), 2);
    output.write(reinterpret_cast<const char*>(&bits_per_sample), 2);
    output.write("data", 4);
    output.write(reinterpret_cast<const char*>(&data_size), 4);
    output.write(reinterpret_cast<const char*>(samples.data()), data_size);
    if (!output)
        throw std::runtime_error("write_wav: failed to write output stream");
}

LoadedAudio read_wav_interleaved(const std::string& path, std::uint64_t max_riff_bytes,
                                 std::size_t max_samples) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input)
        throw std::runtime_error("read_wav: cannot open " + path);
    const auto file_size = input.tellg();
    if (file_size < 12)
        throw std::runtime_error("read_wav: truncated RIFF header");
    input.seekg(0);
    auto read = [&](void* destination, std::size_t count) {
        if (!input.read(static_cast<char*>(destination), static_cast<std::streamsize>(count)))
            throw std::runtime_error("read_wav: truncated chunk");
    };

    char riff[4]{};
    read(riff, 4);
    if (std::string(riff, 4) != "RIFF")
        throw std::runtime_error("read_wav: not a RIFF file");
    std::uint32_t riff_size = 0;
    read(&riff_size, 4);
    const auto riff_end = static_cast<std::uint64_t>(riff_size) + 8;
    if (riff_size < 4 || riff_end > static_cast<std::uint64_t>(file_size))
        throw std::runtime_error("read_wav: truncated RIFF payload");
    if (riff_end > max_riff_bytes)
        throw std::invalid_argument("read_wav: RIFF payload exceeds the input size limit");
    char wave[4]{};
    read(wave, 4);
    if (std::string(wave, 4) != "WAVE")
        throw std::runtime_error("read_wav: not a WAVE file");

    std::int32_t sample_rate = 0;
    std::uint16_t num_channels = 0;
    std::uint16_t audio_format = 0;
    std::uint16_t bits_per_sample = 0;
    std::vector<char> data;
    while (static_cast<std::uint64_t>(input.tellg()) < riff_end) {
        if (riff_end - static_cast<std::uint64_t>(input.tellg()) < 8)
            throw std::runtime_error("read_wav: truncated chunk header");
        char id[4]{};
        read(id, 4);
        std::uint32_t size = 0;
        read(&size, 4);
        const auto padded_size = static_cast<std::uint64_t>(size) + (size & 1U);
        if (padded_size > riff_end - static_cast<std::uint64_t>(input.tellg()))
            throw std::runtime_error("read_wav: chunk exceeds RIFF payload");
        if (std::string(id, 4) == "fmt ") {
            if (size < 16)
                throw std::runtime_error("read_wav: invalid fmt chunk");
            read(&audio_format, 2);
            read(&num_channels, 2);
            read(&sample_rate, 4);
            input.seekg(6, std::ios::cur);
            read(&bits_per_sample, 2);
            if (size > 16)
                input.seekg(size - 16, std::ios::cur);
        } else if (std::string(id, 4) == "data") {
            if (max_samples && (static_cast<std::size_t>(size) + 3U) / 4U > max_samples)
                throw std::invalid_argument("read_wav: input exceeds the task sample limit");
            data.resize(static_cast<std::size_t>(size));
            read(data.data(), size);
        } else {
            input.seekg(size, std::ios::cur);
        }
        if (size & 1U)
            input.seekg(1, std::ios::cur);
        if (!input)
            throw std::runtime_error("read_wav: truncated chunk");
    }

    if (num_channels == 0 || sample_rate <= 0)
        throw std::runtime_error("read_wav: invalid sample rate or channel count");
    LoadedAudio result;
    result.sample_rate = sample_rate;
    result.channels = num_channels;
    const std::size_t bytes_per_sample = bits_per_sample / 8;
    if (bytes_per_sample == 0 || data.size() % (bytes_per_sample * num_channels) != 0)
        throw std::runtime_error("read_wav: incomplete sample frame");
    if (max_samples && data.size() / bytes_per_sample > max_samples)
        throw std::invalid_argument("read_wav: input exceeds the task sample limit");
    if (audio_format == 3 && bits_per_sample == 32) {
        result.samples.resize(data.size() / sizeof(float));
        if (!data.empty())
            std::memcpy(result.samples.data(), data.data(), data.size());
    } else if (audio_format == 1 && bits_per_sample == 16) {
        result.samples.resize(data.size() / sizeof(std::int16_t));
        for (std::size_t index = 0; index < result.samples.size(); ++index) {
            std::int16_t sample = 0;
            std::memcpy(&sample, data.data() + index * sizeof(sample), sizeof(sample));
            result.samples[index] = static_cast<float>(sample) / 32768.0F;
        }
    } else {
        throw std::runtime_error("read_wav: only float32 or PCM16 WAV is supported");
    }
    return result;
}

AudioResult read_wav(const std::string& path) {
    auto audio = read_wav_interleaved(path);
    const auto channels = static_cast<std::size_t>(audio.channels);
    const auto frames = audio.samples.size() / channels;
    if (frames > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()))
        throw std::runtime_error(
            "read_wav: too many sample frames for the existing mono interface");
    AudioResult result;
    result.sample_rate = audio.sample_rate;
    result.num_samples = static_cast<std::int32_t>(frames);
    if (channels == 1) {
        result.samples = std::move(audio.samples);
    } else {
        result.samples.resize(frames);
        for (std::size_t index = 0; index < frames; ++index) {
            float sum = 0.0F;
            for (std::size_t channel = 0; channel < channels; ++channel)
                sum += audio.samples[index * channels + channel];
            result.samples[index] = sum / static_cast<float>(channels);
        }
    }
    return result;
}

namespace {

void validate_image_shape(const std::string& path, int width, int height, int expected_height,
                          int expected_width, std::size_t max_pixels) {
    // stb reports the signed height of top-down BMPs when probing the header.
    const auto rows = height < 0 ? -static_cast<std::int64_t>(height) : height;
    if (max_pixels &&
        (width <= 0 || rows <= 0 || rows > std::numeric_limits<int>::max() ||
         static_cast<std::size_t>(width) > max_pixels / static_cast<std::size_t>(rows)))
        throw std::invalid_argument("image exceeds the decoded pixel limit: " + path);
    if ((expected_height > 0 && rows != expected_height) ||
        (expected_width > 0 && width != expected_width))
        throw std::invalid_argument("image dimensions do not match the model profile: " + path);
}

LoadedImage read_image_stb(std::FILE* file, const std::string& path, int expected_height,
                           int expected_width, std::size_t max_pixels,
                           std::size_t max_decode_bytes) {
    int width = 0;
    int height = 0;
    int channels = 0;
    if (max_pixels || expected_height > 0 || expected_width > 0) {
        if (max_pixels && std::fseek(file, 0, SEEK_SET) != 0)
            throw std::invalid_argument("image pixel limit requires a seekable file: " + path);
        if (!stbi_info_from_file(file, &width, &height, &channels))
            return {};
        validate_image_shape(path, width, height, expected_height, expected_width, max_pixels);
        if (max_pixels && std::fseek(file, 0, SEEK_SET) != 0)
            throw std::invalid_argument("could not rewind image after checking its dimensions: " +
                                        path);
    }
    std::unique_ptr<unsigned char, decltype(&stbi_image_free)> raw(nullptr, stbi_image_free);
    {
        ImageDecodeBudget budget(max_decode_bytes);
        raw.reset(stbi_load_from_file(file, &width, &height, &channels, 3));
        // Transfer the successful output out of the decoder's allocation scope.
        budget.forget(raw.get());
        if (budget.exhausted())
            throw std::invalid_argument("image exceeds the decoder allocation budget: " + path);
    }
    if (!raw)
        return {};
    validate_image_shape(path, width, height, expected_height, expected_width, max_pixels);

    LoadedImage result;
    result.width = width;
    result.height = height;
    const auto count = static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 3U;
    result.pixels.resize(count);
    for (std::size_t index = 0; index < count; ++index)
        result.pixels[index] = static_cast<float>(raw.get()[index]) / 255.0F;
    return result;
}

#ifdef TRTMC_HAVE_LIBJPEG
// libjpeg reports fatal errors through error_exit, which must not return;
// warnings go through emit_message.
struct PendingVirtArray {
    int pool_id;
    JDIMENSION cols;
    JDIMENSION rows;
    std::size_t elem_bytes;
    std::size_t row_ptr_bytes;
    bool is_barray;
};

constexpr std::size_t kJpegMaxTrackedSlabs = 32U;
constexpr std::size_t kJpegMaxPendingVirtArrays = 16U;

struct JpegErrors {
    jpeg_error_mgr base; // First member: libjpeg passes &base as cinfo->err.
    std::jmp_buf jump;
    bool jump_active;
    bool truncated;
    bool budget_enabled;
    bool budget_exceeded;
    std::size_t budget_remaining;
    bool pool_initialized[JPOOL_NUMPOOLS];
    std::size_t pool_slabs[JPOOL_NUMPOOLS][kJpegMaxTrackedSlabs];
    std::size_t pool_slab_count[JPOOL_NUMPOOLS];
    PendingVirtArray pending_virt[kJpegMaxPendingVirtArrays];
    std::size_t pending_virt_count;
    jpeg_memory_mgr* mem;
    decltype(jpeg_memory_mgr::alloc_small) orig_alloc_small;
    decltype(jpeg_memory_mgr::alloc_large) orig_alloc_large;
    decltype(jpeg_memory_mgr::alloc_sarray) orig_alloc_sarray;
    decltype(jpeg_memory_mgr::alloc_barray) orig_alloc_barray;
    decltype(jpeg_memory_mgr::request_virt_sarray) orig_request_virt_sarray;
    decltype(jpeg_memory_mgr::request_virt_barray) orig_request_virt_barray;
    decltype(jpeg_memory_mgr::realize_virt_arrays) orig_realize_virt_arrays;
};

void restore_jpeg_mem_hooks(JpegErrors* errors) {
    if (errors->mem == nullptr)
        return;
    errors->mem->alloc_small = errors->orig_alloc_small;
    errors->mem->alloc_large = errors->orig_alloc_large;
    errors->mem->alloc_sarray = errors->orig_alloc_sarray;
    errors->mem->alloc_barray = errors->orig_alloc_barray;
    errors->mem->request_virt_sarray = errors->orig_request_virt_sarray;
    errors->mem->request_virt_barray = errors->orig_request_virt_barray;
    errors->mem->realize_virt_arrays = errors->orig_realize_virt_arrays;
    errors->mem = nullptr;
}

struct JpegDecompressGuard {
    jpeg_decompress_struct* cinfo;
    JpegErrors* errors;
    ~JpegDecompressGuard() {
        restore_jpeg_mem_hooks(errors);
        jpeg_destroy_decompress(cinfo);
    }
};

void jpeg_error_exit(j_common_ptr cinfo) {
    std::longjmp(reinterpret_cast<JpegErrors*>(cinfo->err)->jump, 1);
}

// Like Pillow, tolerate recoverable warnings (such as extraneous bytes before
// a marker), but abort immediately on truncated files and incomplete entropy
// scans so libjpeg does not finish preloading discarded progressive scans.
void jpeg_emit_message(j_common_ptr cinfo, int level) {
    auto* errors = reinterpret_cast<JpegErrors*>(cinfo->err);
    if (level < 0 &&
        (errors->base.msg_code == JWRN_JPEG_EOF || errors->base.msg_code == JWRN_HIT_MARKER)) {
        errors->truncated = true;
        if (errors->jump_active)
            std::longjmp(errors->jump, 1);
    }
}

bool charge_jpeg_budget(JpegErrors* errors, std::size_t bytes) {
    if (!errors->budget_enabled)
        return true;
    if (bytes > errors->budget_remaining) {
        errors->budget_exceeded = true;
        return false;
    }
    errors->budget_remaining -= bytes;
    return true;
}

// Conservative model of libjpeg/libjpeg-turbo jmemmgr.c backing pool slabs so
// pre-hook initialization, unused small-pool slop, and large-pool headers are
// charged against max_decode_bytes rather than only logical request sizes.
constexpr std::size_t kJpegPreHookInitBytes = 2560U;
constexpr std::size_t kJpegSmallAlignBytes = 32U;
constexpr std::size_t kJpegSmallPoolHeaderBytes = 64U;
constexpr std::size_t kJpegLargePoolHeaderBytes = 96U;
constexpr std::size_t kJpegRowAlignBytes = 64U;
constexpr std::size_t kJpegVirtControlBytes = 160U;
constexpr std::size_t kJpegMaxAllocChunkBytes = 1000000000U;
constexpr std::size_t kJpegStagingChunkTargetBytes = 256U * 1024U;
constexpr std::size_t kJpegMinStagingChunkRows = 16U;

bool charge_jpeg_small_pool(JpegErrors* errors, int pool_id, std::size_t bytes) {
    if (!errors->budget_enabled)
        return true;
    constexpr std::size_t kFirstSlop[JPOOL_NUMPOOLS] = {1600U, 16000U};
    constexpr std::size_t kExtraSlop[JPOOL_NUMPOOLS] = {0U, 5000U};
    constexpr std::size_t kMaxSlop = 16000U;
    if (bytes > std::numeric_limits<std::size_t>::max() - (kJpegSmallAlignBytes - 1U) - kMaxSlop -
                    kJpegSmallPoolHeaderBytes) {
        errors->budget_exceeded = true;
        return false;
    }
    const std::size_t aligned =
        (bytes + (kJpegSmallAlignBytes - 1U)) & ~(kJpegSmallAlignBytes - 1U);
    if (pool_id < 0 || pool_id >= JPOOL_NUMPOOLS)
        return charge_jpeg_budget(errors, aligned + kJpegSmallPoolHeaderBytes);
    for (std::size_t i = 0; i < errors->pool_slab_count[pool_id]; ++i) {
        if (aligned <= errors->pool_slabs[pool_id][i]) {
            errors->pool_slabs[pool_id][i] -= aligned;
            return true;
        }
    }
    const std::size_t slop =
        errors->pool_initialized[pool_id] ? kExtraSlop[pool_id] : kFirstSlop[pool_id];
    if (!charge_jpeg_budget(errors, aligned + slop + kJpegSmallPoolHeaderBytes))
        return false;
    errors->pool_initialized[pool_id] = true;
    if (slop > 0 && errors->pool_slab_count[pool_id] < kJpegMaxTrackedSlabs)
        errors->pool_slabs[pool_id][errors->pool_slab_count[pool_id]++] = slop;
    return true;
}

bool charge_jpeg_large(JpegErrors* errors, std::size_t bytes) {
    if (!errors->budget_enabled)
        return true;
    const std::size_t chunks =
        bytes > kJpegMaxAllocChunkBytes ? ((bytes - 1U) / kJpegMaxAllocChunkBytes) + 1U : 1U;
    const std::size_t overhead = chunks * kJpegLargePoolHeaderBytes;
    if (bytes > std::numeric_limits<std::size_t>::max() - overhead) {
        errors->budget_exceeded = true;
        return false;
    }
    return charge_jpeg_budget(errors, bytes + overhead);
}

bool charge_jpeg_2d(JpegErrors* errors, int pool_id, JDIMENSION cols, JDIMENSION rows,
                    std::size_t elem_bytes, std::size_t row_ptr_bytes) {
    if (!errors->budget_enabled)
        return true;
    const auto cols_sz = static_cast<std::size_t>(cols);
    const auto rows_sz = static_cast<std::size_t>(rows);
    if (cols_sz >
            (std::numeric_limits<std::size_t>::max() - (kJpegRowAlignBytes - 1U)) / elem_bytes ||
        rows_sz > std::numeric_limits<std::size_t>::max() / row_ptr_bytes) {
        errors->budget_exceeded = true;
        return false;
    }
    const std::size_t row_bytes =
        ((cols_sz * elem_bytes) + (kJpegRowAlignBytes - 1U)) & ~(kJpegRowAlignBytes - 1U);
    if (row_bytes > 0 && rows_sz > std::numeric_limits<std::size_t>::max() / row_bytes) {
        errors->budget_exceeded = true;
        return false;
    }
    const std::size_t data_bytes = row_bytes * rows_sz;
    const std::size_t ptr_bytes = rows_sz * row_ptr_bytes;
    return charge_jpeg_small_pool(errors, pool_id, ptr_bytes) &&
           charge_jpeg_large(errors, data_bytes);
}

void* tracked_jpeg_alloc_small(j_common_ptr cinfo, int pool_id, std::size_t bytes) {
    auto* errors = reinterpret_cast<JpegErrors*>(cinfo->err);
    if (!charge_jpeg_small_pool(errors, pool_id, bytes))
        std::longjmp(errors->jump, 1);
    return errors->orig_alloc_small(cinfo, pool_id, bytes);
}

void* tracked_jpeg_alloc_large(j_common_ptr cinfo, int pool_id, std::size_t bytes) {
    auto* errors = reinterpret_cast<JpegErrors*>(cinfo->err);
    if (!charge_jpeg_large(errors, bytes))
        std::longjmp(errors->jump, 1);
    return errors->orig_alloc_large(cinfo, pool_id, bytes);
}

JSAMPARRAY tracked_jpeg_alloc_sarray(j_common_ptr cinfo, int pool_id, JDIMENSION samples_per_row,
                                     JDIMENSION num_rows) {
    auto* errors = reinterpret_cast<JpegErrors*>(cinfo->err);
    if (!charge_jpeg_2d(errors, pool_id, samples_per_row, num_rows, sizeof(JSAMPLE),
                        sizeof(JSAMPROW)))
        std::longjmp(errors->jump, 1);
    return errors->orig_alloc_sarray(cinfo, pool_id, samples_per_row, num_rows);
}

JBLOCKARRAY tracked_jpeg_alloc_barray(j_common_ptr cinfo, int pool_id, JDIMENSION blocks_per_row,
                                      JDIMENSION num_rows) {
    auto* errors = reinterpret_cast<JpegErrors*>(cinfo->err);
    if (!charge_jpeg_2d(errors, pool_id, blocks_per_row, num_rows, sizeof(JBLOCK),
                        sizeof(JBLOCKROW)))
        std::longjmp(errors->jump, 1);
    return errors->orig_alloc_barray(cinfo, pool_id, blocks_per_row, num_rows);
}

bool record_pending_virt_array(JpegErrors* errors, int pool_id, JDIMENSION cols, JDIMENSION rows,
                               std::size_t elem_bytes, std::size_t row_ptr_bytes, bool is_barray) {
    if (!charge_jpeg_small_pool(errors, pool_id, kJpegVirtControlBytes))
        return false;
    if (errors->pending_virt_count < kJpegMaxPendingVirtArrays) {
        errors->pending_virt[errors->pending_virt_count++] = {pool_id,    cols,          rows,
                                                              elem_bytes, row_ptr_bytes, is_barray};
        return true;
    }
    return charge_jpeg_2d(errors, pool_id, cols, rows, elem_bytes, row_ptr_bytes);
}

jvirt_sarray_ptr tracked_jpeg_request_virt_sarray(j_common_ptr cinfo, int pool_id, boolean pre_zero,
                                                  JDIMENSION samples_per_row, JDIMENSION num_rows,
                                                  JDIMENSION max_access) {
    auto* errors = reinterpret_cast<JpegErrors*>(cinfo->err);
    if (!record_pending_virt_array(errors, pool_id, samples_per_row, num_rows, sizeof(JSAMPLE),
                                   sizeof(JSAMPROW), false))
        std::longjmp(errors->jump, 1);
    return errors->orig_request_virt_sarray(cinfo, pool_id, pre_zero, samples_per_row, num_rows,
                                            max_access);
}

jvirt_barray_ptr tracked_jpeg_request_virt_barray(j_common_ptr cinfo, int pool_id, boolean pre_zero,
                                                  JDIMENSION blocks_per_row, JDIMENSION num_rows,
                                                  JDIMENSION max_access) {
    auto* errors = reinterpret_cast<JpegErrors*>(cinfo->err);
    if (!record_pending_virt_array(errors, pool_id, blocks_per_row, num_rows, sizeof(JBLOCK),
                                   sizeof(JBLOCKROW), true))
        std::longjmp(errors->jump, 1);
    return errors->orig_request_virt_barray(cinfo, pool_id, pre_zero, blocks_per_row, num_rows,
                                            max_access);
}

void tracked_jpeg_realize_virt_arrays(j_common_ptr cinfo) {
    auto* errors = reinterpret_cast<JpegErrors*>(cinfo->err);
    for (const bool barray_pass : {false, true}) {
        for (std::size_t i = errors->pending_virt_count; i > 0; --i) {
            const auto& entry = errors->pending_virt[i - 1U];
            if (entry.is_barray != barray_pass)
                continue;
            if (!charge_jpeg_2d(errors, entry.pool_id, entry.cols, entry.rows, entry.elem_bytes,
                                entry.row_ptr_bytes))
                std::longjmp(errors->jump, 1);
        }
    }
    errors->pending_virt_count = 0U;
    errors->orig_realize_virt_arrays(cinfo);
}

void install_jpeg_budget_hooks(jpeg_decompress_struct* cinfo, JpegErrors* errors) {
    if (!errors->budget_enabled || cinfo->mem == nullptr)
        return;
    errors->pool_initialized[JPOOL_PERMANENT] = true;
    errors->pool_slab_count[JPOOL_PERMANENT] = 0U;
    errors->mem = cinfo->mem;
    errors->orig_alloc_small = cinfo->mem->alloc_small;
    errors->orig_alloc_large = cinfo->mem->alloc_large;
    errors->orig_alloc_sarray = cinfo->mem->alloc_sarray;
    errors->orig_alloc_barray = cinfo->mem->alloc_barray;
    errors->orig_request_virt_sarray = cinfo->mem->request_virt_sarray;
    errors->orig_request_virt_barray = cinfo->mem->request_virt_barray;
    errors->orig_realize_virt_arrays = cinfo->mem->realize_virt_arrays;
    cinfo->mem->alloc_small = tracked_jpeg_alloc_small;
    cinfo->mem->alloc_large = tracked_jpeg_alloc_large;
    cinfo->mem->alloc_sarray = tracked_jpeg_alloc_sarray;
    cinfo->mem->alloc_barray = tracked_jpeg_alloc_barray;
    cinfo->mem->request_virt_sarray = tracked_jpeg_request_virt_sarray;
    cinfo->mem->request_virt_barray = tracked_jpeg_request_virt_barray;
    cinfo->mem->realize_virt_arrays = tracked_jpeg_realize_virt_arrays;
    const auto cap = std::min<std::size_t>(
        errors->budget_remaining, static_cast<std::size_t>(std::numeric_limits<long>::max()));
    cinfo->mem->max_memory_to_use = static_cast<long>(cap);
}

bool is_jpeg_budget_failure(const JpegErrors& errors) {
    return errors.budget_exceeded ||
           (errors.budget_enabled && (errors.base.msg_code == JERR_OUT_OF_MEMORY ||
                                      errors.base.msg_code == JERR_NO_BACKING_STORE));
}

enum class JpegProbe { kReady, kCmyk, kFailed };

// Runs header-stage libjpeg calls that can longjmp, with no live C++ objects
// between setjmp and a jump.
JpegProbe probe_jpeg_header(jpeg_decompress_struct* cinfo, JpegErrors* errors, std::FILE* file) {
    if (setjmp(errors->jump) != 0) {
        errors->jump_active = false;
        return JpegProbe::kFailed;
    }
    errors->jump_active = true;
    jpeg_create_decompress(cinfo);
    install_jpeg_budget_hooks(cinfo, errors);
    jpeg_stdio_src(cinfo, file);
    jpeg_read_header(cinfo, TRUE);
    if (cinfo->data_precision != 8) {
        errors->jump_active = false;
        return JpegProbe::kFailed;
    }
    if (cinfo->jpeg_color_space == JCS_CMYK || cinfo->jpeg_color_space == JCS_YCCK) {
        errors->jump_active = false;
        return JpegProbe::kCmyk;
    }
    // Pillow's defaults: accurate integer IDCT and smooth chroma upsampling,
    // no decoder-side scaling.
    cinfo->out_color_space = JCS_RGB;
    cinfo->dct_method = JDCT_ISLOW;
    cinfo->do_fancy_upsampling = TRUE;
    jpeg_calc_output_dimensions(cinfo);
    errors->jump_active = false;
    return JpegProbe::kReady;
}

// Validates JPEG tables and allocates libjpeg workspace before the caller
// allocates the full float image buffer.
bool start_jpeg_decompress(jpeg_decompress_struct* cinfo, JpegErrors* errors, JSAMPARRAY* row,
                           std::size_t row_stride) {
    if (setjmp(errors->jump) != 0) {
        errors->jump_active = false;
        return false;
    }
    errors->jump_active = true;
    jpeg_start_decompress(cinfo);
    if (errors->truncated || cinfo->output_components != 3 ||
        static_cast<std::size_t>(cinfo->output_width) * 3U != row_stride) {
        errors->jump_active = false;
        return false;
    }
    *row = (*cinfo->mem->alloc_sarray)(reinterpret_cast<j_common_ptr>(cinfo), JPOOL_IMAGE,
                                       static_cast<JDIMENSION>(row_stride), 1);
    errors->jump_active = false;
    return !errors->truncated;
}

// Runs a single scanline read that can longjmp, with no live C++ objects
// between setjmp and a jump.
bool read_jpeg_scanline(jpeg_decompress_struct* cinfo, JpegErrors* errors, JSAMPARRAY row) {
    if (setjmp(errors->jump) != 0) {
        errors->jump_active = false;
        return false;
    }
    errors->jump_active = true;
    const bool ok = jpeg_read_scanlines(cinfo, row, 1) == 1 && !errors->truncated;
    errors->jump_active = false;
    return ok;
}

// Finishes decompression after all scanlines have been read.
bool finish_jpeg_decompress(jpeg_decompress_struct* cinfo, JpegErrors* errors) {
    if (setjmp(errors->jump) != 0) {
        errors->jump_active = false;
        return false;
    }
    errors->jump_active = true;
    jpeg_finish_decompress(cinfo);
    errors->jump_active = false;
    return !errors->truncated;
}

std::size_t jpeg_staging_chunk_rows(std::size_t height, std::size_t row_stride) {
    const std::size_t target =
        std::max(kJpegMinStagingChunkRows,
                 kJpegStagingChunkTargetBytes / std::max<std::size_t>(row_stride, 1U));
    return std::min(height, target);
}

// Stages decoded scanlines in fixed-size 8-bit slabs so truncated JPEGs fail
// before large allocations and valid large JPEGs never hold two float buffers
// during vector growth.
bool decode_jpeg_rows(jpeg_decompress_struct* cinfo, JpegErrors* errors, JSAMPARRAY row,
                      std::size_t height, std::size_t row_stride, std::size_t chunk_rows,
                      std::size_t num_chunks, std::vector<float>* pixels) {
    std::vector<std::vector<std::uint8_t>> chunks;
    for (std::size_t y = 0; y < height; ++y) {
        if (!read_jpeg_scanline(cinfo, errors, row))
            return false;
        if (chunks.empty())
            chunks.reserve(num_chunks);
        const std::size_t row_in_chunk = y % chunk_rows;
        if (row_in_chunk == 0) {
            const std::size_t rows_here = std::min(chunk_rows, height - y);
            chunks.emplace_back(rows_here * row_stride);
        }
        std::memcpy(chunks.back().data() + row_in_chunk * row_stride, row[0], row_stride);
    }
    if (!finish_jpeg_decompress(cinfo, errors))
        return false;
    pixels->resize(height * row_stride);
    float* target = pixels->data();
    for (auto& chunk : chunks) {
        for (const std::uint8_t sample : chunk)
            *target++ = static_cast<float>(sample) / 255.0F;
        std::vector<std::uint8_t>{}.swap(chunk);
    }
    return true;
}

// Decode like Pillow's JPEG plugin, which links libjpeg-turbo with the same
// IDCT and chroma upsampling settings. Orientation metadata is not applied.
LoadedImage read_jpeg(std::FILE* file, const std::string& path, int expected_height,
                      int expected_width, std::size_t max_pixels, std::size_t max_decode_bytes,
                      bool* fallback_to_stb) {
    jpeg_decompress_struct cinfo{};
    JpegErrors errors{};
    errors.budget_enabled = max_decode_bytes > 0;
    errors.budget_remaining = max_decode_bytes;
    // Charge memory that jpeg_create_decompress() allocates (memory manager
    // plus the initial JPOOL_PERMANENT slab) before instantiating libjpeg so
    // undersized budgets reject inputs without allocating decoder heap.
    if (!charge_jpeg_budget(&errors, kJpegPreHookInitBytes))
        throw std::invalid_argument("image exceeds the decoder allocation budget: " + path);
    cinfo.err = jpeg_std_error(&errors.base);
    errors.base.error_exit = jpeg_error_exit;
    errors.base.emit_message = jpeg_emit_message;
    const JpegDecompressGuard guard{&cinfo, &errors};

    const auto probe = probe_jpeg_header(&cinfo, &errors, file);
    if (is_jpeg_budget_failure(errors))
        throw std::invalid_argument("image exceeds the decoder allocation budget: " + path);
    if (probe == JpegProbe::kFailed) {
        if (errors.base.msg_code == JERR_IMAGE_TOO_BIG)
            *fallback_to_stb = true;
        return {};
    }
    if (probe == JpegProbe::kCmyk) {
        *fallback_to_stb = true;
        return {};
    }
    if (cinfo.output_width == 0 || cinfo.output_height == 0 ||
        cinfo.output_width > static_cast<JDIMENSION>(std::numeric_limits<int>::max()) ||
        cinfo.output_height > static_cast<JDIMENSION>(std::numeric_limits<int>::max()))
        return {};

    const auto width = static_cast<int>(cinfo.output_width);
    const auto height = static_cast<int>(cinfo.output_height);
    validate_image_shape(path, width, height, expected_height, expected_width, max_pixels);

    const auto width_sz = static_cast<std::size_t>(width);
    const auto height_sz = static_cast<std::size_t>(height);
    if (width_sz > std::numeric_limits<std::size_t>::max() / 3U ||
        height_sz > std::numeric_limits<std::size_t>::max() / (width_sz * 3U))
        throw std::invalid_argument("image exceeds the decoder allocation budget: " + path);
    const std::size_t row_stride = width_sz * 3U;
    const std::size_t pixel_count = row_stride * height_sz;
    const std::size_t chunk_rows = jpeg_staging_chunk_rows(height_sz, row_stride);
    const std::size_t num_chunks = (height_sz + chunk_rows - 1U) / chunk_rows;
    const std::size_t chunk_meta_bytes = num_chunks * sizeof(std::vector<std::uint8_t>);
    if (pixel_count > std::numeric_limits<std::size_t>::max() - chunk_meta_bytes)
        throw std::invalid_argument("image exceeds the decoder allocation budget: " + path);
    const std::size_t staging_bytes = pixel_count + chunk_meta_bytes;

    if (!charge_jpeg_budget(&errors, staging_bytes))
        throw std::invalid_argument("image exceeds the decoder allocation budget: " + path);
    // Match stb_image's decoded RGB size ceiling (3 * w * h + 1 <= INT_MAX) so
    // unbounded reads reject oversized headers before allocating output buffers.
    if (pixel_count > static_cast<std::size_t>(std::numeric_limits<int>::max()) - 1U)
        return {};
    if (errors.budget_enabled && cinfo.mem != nullptr) {
        // max_memory_to_use is a total cap over libjpeg's own allocations
        // (including header allocations already made), so subtract only the
        // non-libjpeg staging charge from the original budget.
        const std::size_t libjpeg_cap =
            max_decode_bytes > staging_bytes ? max_decode_bytes - staging_bytes : 0U;
        const auto cap = std::min<std::size_t>(
            libjpeg_cap, static_cast<std::size_t>(std::numeric_limits<long>::max()));
        cinfo.mem->max_memory_to_use = static_cast<long>(cap);
    }

    JSAMPARRAY row = nullptr;
    if (!start_jpeg_decompress(&cinfo, &errors, &row, row_stride)) {
        if (is_jpeg_budget_failure(errors))
            throw std::invalid_argument("image exceeds the decoder allocation budget: " + path);
        return {};
    }

    LoadedImage result;
    result.width = width;
    result.height = height;
    if (!decode_jpeg_rows(&cinfo, &errors, row, height_sz, row_stride, chunk_rows, num_chunks,
                          &result.pixels)) {
        if (is_jpeg_budget_failure(errors))
            throw std::invalid_argument("image exceeds the decoder allocation budget: " + path);
        return {};
    }
    return result;
}
#endif

struct FileCloser {
    void operator()(std::FILE* stream) const noexcept { std::fclose(stream); }
};

} // namespace

LoadedImage read_image(const std::string& path, int expected_height, int expected_width,
                       std::size_t max_pixels, std::size_t max_decode_bytes) {
    const std::unique_ptr<std::FILE, FileCloser> file(std::fopen(path.c_str(), "rb"));
    if (!file)
        return {};

#ifdef TRTMC_HAVE_LIBJPEG
    if (std::fseek(file.get(), 0, SEEK_SET) == 0) {
        unsigned char signature[2]{};
        const bool is_jpeg = std::fread(signature, 1, 2, file.get()) == 2 && signature[0] == 0xff &&
                             signature[1] == 0xd8;
        if (std::fseek(file.get(), 0, SEEK_SET) != 0)
            throw std::invalid_argument("could not rewind image after probing its format: " + path);
        if (is_jpeg) {
            bool fallback_to_stb = false;
            auto image = read_jpeg(file.get(), path, expected_height, expected_width, max_pixels,
                                   max_decode_bytes, &fallback_to_stb);
            if (!fallback_to_stb)
                return image;
            // Keep the existing stb_image path for CMYK/YCCK inputs and
            // dimensions exceeding libjpeg's JPEG_MAX_DIMENSION limit.
            if (std::fseek(file.get(), 0, SEEK_SET) != 0)
                throw std::invalid_argument(
                    "could not rewind JPEG before falling back to stb_image: " + path);
        }
    }
#endif
    return read_image_stb(file.get(), path, expected_height, expected_width, max_pixels,
                          max_decode_bytes);
}

void save_png(const std::string& path, const std::vector<float>& pixels, int width, int height,
              int channels) {
    save_png(path, Span<const float>{pixels.data(), pixels.size()}, width, height, channels);
}

void save_png(const std::string& path, Span<const float> pixels, int width, int height,
              int channels) {
    if (width <= 0 || height <= 0 || channels < 1 || channels > 4 ||
        width > std::numeric_limits<int>::max() / channels)
        throw std::runtime_error("save_png: invalid image dimensions or channel count");
    const auto expected = static_cast<std::size_t>(width) * static_cast<std::size_t>(height) *
                          static_cast<std::size_t>(channels);
    if (pixels.size() != expected)
        throw std::runtime_error("save_png: pixel buffer size does not match dimensions");

    std::vector<std::uint8_t> output(expected);
    for (std::size_t index = 0; index < expected; ++index) {
        if (!std::isfinite(pixels[index]))
            throw std::runtime_error("save_png: pixel is not finite");
        const float value = std::clamp(pixels[index], 0.0F, 1.0F);
        output[index] = static_cast<std::uint8_t>(value * 255.0F + 0.5F);
    }
    std::ofstream file(path, std::ios::binary);
    if (!file)
        throw std::runtime_error("save_png: unable to open " + path);
    const auto write = [](void* context, void* data, int size) {
        auto& stream = *static_cast<std::ofstream*>(context);
        stream.write(static_cast<const char*>(data), size);
    };
    const bool encoded = stbi_write_png_to_func(write, &file, width, height, channels,
                                                output.data(), width * channels) != 0;
    file.close();
    if (!encoded || !file)
        throw std::runtime_error("save_png: unable to write " + path);
}

void save_png(const ImageResult& image, const std::string& path) {
    const auto count =
        static_cast<std::size_t>(image.height) * static_cast<std::size_t>(image.width) * 3U;
    if (image.pixels.size() < count)
        throw std::runtime_error("save_png: image pixel buffer is smaller than one frame");
    if (image.pixels.size() == count) {
        save_png(path, image.pixels, image.width, image.height);
        return;
    }
    save_png(path, Span<const float>{image.pixels.data(), count}, image.width, image.height);
}

} // namespace trtmc::cli::io
