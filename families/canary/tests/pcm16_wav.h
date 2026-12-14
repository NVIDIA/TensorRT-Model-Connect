/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t wav_u16(const unsigned char* p) {
    return (uint32_t)p[0] | (uint32_t)p[1] << 8;
}
static uint32_t wav_u32(const unsigned char* p) {
    return wav_u16(p) | wav_u16(p + 2) << 16;
}

// Read interleaved PCM16 fixture samples. RIFF metadata chunks and their padding
// are outside the audio data. Bound the declared lengths against the file first.
static float* read_canary_pcm16(const char* path, size_t* count, uint32_t* rate,
                                uint32_t* channels) {
    FILE* f = fopen(path, "rb");
    if (!f)
        return NULL;
    unsigned char header[16];
    float* pcm = NULL;
    long file_size;
    uint32_t remaining;
    *channels = 0;
    if (fseek(f, 0, SEEK_END) || (file_size = ftell(f)) < 12 || fseek(f, 0, SEEK_SET) ||
        fread(header, 1, 12, f) != 12 || memcmp(header, "RIFF", 4) || memcmp(header + 8, "WAVE", 4))
        goto fail;
    remaining = wav_u32(header + 4);
    if (remaining < 4 || remaining > (uint64_t)file_size - 8)
        goto fail;
    remaining -= 4;
    while (remaining >= 8) {
        if (fread(header, 1, 8, f) != 8)
            goto fail;
        remaining -= 8;
        const uint32_t bytes = wav_u32(header + 4);
        const uint32_t pad = bytes % 2;
        if (bytes > remaining || pad > remaining - bytes)
            goto fail;
        remaining -= bytes + pad;
        if (!memcmp(header, "fmt ", 4)) {
            if (bytes < 16 || fread(header, 1, 16, f) != 16 || wav_u16(header) != 1 ||
                wav_u16(header + 14) != 16)
                goto fail;
            *channels = wav_u16(header + 2);
            *rate = wav_u32(header + 4);
            if (!*channels || !*rate || *rate > INT32_MAX ||
                wav_u16(header + 12) != 2 * *channels ||
                fseek(f, (long)(bytes - 16 + pad), SEEK_CUR))
                goto fail;
        } else if (!memcmp(header, "data", 4)) {
            if (!*channels || !bytes || bytes % (2 * *channels) != 0)
                goto fail;
            *count = bytes / 2;
            if (*count > SIZE_MAX / sizeof(float))
                goto fail;
            pcm = (float*)malloc(*count * sizeof(float));
            if (!pcm)
                goto fail;
            unsigned char chunk[4096];
            size_t i = 0;
            while (i < *count) {
                size_t n = *count - i;
                if (n > sizeof(chunk) / 2)
                    n = sizeof(chunk) / 2;
                if (fread(chunk, 2, n, f) != n)
                    goto fail;
                for (size_t j = 0; j < n; ++j) {
                    uint32_t u = wav_u16(chunk + j * 2);
                    pcm[i + j] = ((int32_t)(u & 0x7fff) - (int32_t)(u & 0x8000)) / 32768.0F;
                }
                i += n;
            }
            fclose(f);
            return pcm;
        } else if (fseek(f, (long)(bytes + pad), SEEK_CUR))
            goto fail;
    }
fail:
    fclose(f);
    free(pcm);
    return NULL;
}
