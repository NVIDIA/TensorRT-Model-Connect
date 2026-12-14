/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "trtmc/language.h"
#include "trtmc/trtmc.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static trtmc_string_view sv(const char* text) {
    trtmc_string_view out;
    out.data = text;
    out.size = strlen(text);
    return out;
}

static unsigned char* read_file(const char* path, uint64_t* out_size) {
    FILE* f = fopen(path, "rb");
    if (!f)
        return NULL;
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return NULL;
    }
    long len = ftell(f);
    if (len <= 0 || fseek(f, 0, SEEK_SET) != 0) {
        fclose(f);
        return NULL;
    }
    unsigned char* buf = (unsigned char*)malloc((size_t)len);
    if (!buf) {
        fclose(f);
        return NULL;
    }
    if (fread(buf, 1, (size_t)len, f) != (size_t)len) {
        free(buf);
        fclose(f);
        return NULL;
    }
    fclose(f);
    *out_size = (uint64_t)len;
    return buf;
}

static void print_error(const trtmc_core_api_v1* core, trtmc_error* error) {
    if (error) {
        trtmc_string_view msg = core->error_message(error);
        fprintf(stderr, "C SDK error: %.*s\n", (int)msg.size, msg.data);
        core->error_release(error);
    }
}

static void print_json_escaped(trtmc_string_view text) {
    for (uint64_t i = 0; i < text.size; ++i) {
        unsigned char ch = (unsigned char)text.data[i];
        switch (ch) {
        case '"':
            printf("\\\"");
            break;
        case '\\':
            printf("\\\\");
            break;
        case '\b':
            printf("\\b");
            break;
        case '\f':
            printf("\\f");
            break;
        case '\n':
            printf("\\n");
            break;
        case '\r':
            printf("\\r");
            break;
        case '\t':
            printf("\\t");
            break;
        default:
            if (ch < 0x20)
                printf("\\u%04x", (unsigned int)ch);
            else
                putchar(ch);
            break;
        }
    }
}

/* Usage:
 *   video_llava_c_sdk_test BUNDLE RUNTIME_ROOT MODE PROMPT NUM_IMAGES [PATH H W]... [PATH H W]...
 * For mode=image: NUM_IMAGES=1, 0 video frames.
 * For mode=video: NUM_IMAGES=0, N>=1 video frames.
 * For mode=image_video: NUM_IMAGES=1, N>=1 video frames.
 */
int main(int argc, char** argv) {
    if (argc < 9) {
        fprintf(stderr, "usage: video_llava_c_sdk_test BUNDLE RUNTIME_ROOT MODE PROMPT NUM_IMAGES "
                        "PATH H W ...\n");
        return 2;
    }
    const char* bundle_path = argv[1];
    const char* runtime_root = argv[2];
    const char* mode = argv[3];
    const char* prompt = argv[4];
    const size_t num_images = (size_t)strtoul(argv[5], NULL, 10);
    const size_t rem = (size_t)(argc - 6);
    if (rem == 0 || rem % 3 != 0) {
        fprintf(stderr, "Invalid image/frame triple arguments\n");
        return 2;
    }
    const size_t total_items = rem / 3;
    if (num_images > total_items) {
        fprintf(stderr, "NUM_IMAGES exceeds supplied media items\n");
        return 2;
    }
    const size_t num_frames = total_items - num_images;

    unsigned char** buffers = (unsigned char**)calloc(total_items, sizeof(unsigned char*));
    trtmc_image_input_v1* items =
        (trtmc_image_input_v1*)calloc(total_items, sizeof(trtmc_image_input_v1));
    if (!buffers || !items) {
        free(buffers);
        free(items);
        return 1;
    }
    for (size_t i = 0; i < total_items; ++i) {
        const char* path = argv[6 + i * 3];
        const uint32_t h = (uint32_t)strtoul(argv[6 + i * 3 + 1], NULL, 10);
        const uint32_t w = (uint32_t)strtoul(argv[6 + i * 3 + 2], NULL, 10);
        uint64_t sz = 0;
        buffers[i] = read_file(path, &sz);
        if (!buffers[i]) {
            fprintf(stderr, "Failed to read RGB fixture: %s\n", path);
            for (size_t j = 0; j < i; ++j)
                free(buffers[j]);
            free(buffers);
            free(items);
            return 1;
        }
        items[i].data = buffers[i];
        items[i].byte_size = sz;
        items[i].height = h;
        items[i].width = w;
        items[i].channels = 3;
        items[i].format = TRTMC_IMAGE_UINT8;
    }

    const trtmc_core_api_v1* core = NULL;
    if (trtmc_get_api(1, 0, &core) != TRTMC_OK || !core) {
        fprintf(stderr, "Failed to obtain trtmc core API v1\n");
        for (size_t i = 0; i < total_items; ++i)
            free(buffers[i]);
        free(buffers);
        free(items);
        return 1;
    }

    trtmc_load_options_v1 opts;
    memset(&opts, 0, sizeof(opts));
    opts.struct_size = sizeof(opts);
    opts.runtime_root = sv(runtime_root);

    trtmc_model* model = NULL;
    trtmc_error* error = NULL;
    int rc = 0;
    if (core->model_load(sv(bundle_path), &opts, &model, &error) != TRTMC_OK) {
        print_error(core, error);
        rc = 1;
        goto cleanup;
    }

    trtmc_config_entry_v1 entries[2];
    memset(entries, 0, sizeof(entries));
    entries[0].name = sv("max_new_tokens");
    entries[0].value.kind = TRTMC_CONFIG_I64;
    entries[0].value.as.i64 = 8;
    entries[1].name = sv("temperature");
    entries[1].value.kind = TRTMC_CONFIG_F64;
    entries[1].value.as.f64 = 0.0;
    trtmc_config_view_v1 cfg = {entries, 2};

    const trtmc_api_header* header = NULL;
    trtmc_result* result = NULL;
    trtmc_text_result_view_v1 view;
    memset(&view, 0, sizeof(view));
    trtmc_status st = TRTMC_INVALID_ARGUMENT;

    if (strcmp(mode, "image") == 0 && num_images == 1 && num_frames == 0) {
        st = core->model_get_task_api(model, sv(TRTMC_TASK_IMAGES_TEXT_TO_TEXT), 1, 0, &header,
                                      &error);
        if (st == TRTMC_OK) {
            const trtmc_images_text_to_text_api_v1* api =
                (const trtmc_images_text_to_text_api_v1*)header;
            trtmc_images_text_part_v1 parts[2];
            memset(parts, 0, sizeof(parts));
            parts[0].kind = TRTMC_MEDIA_IMAGE;
            parts[0].content.image = items[0];
            parts[1].kind = TRTMC_MEDIA_TEXT;
            parts[1].content.text = sv(prompt);
            trtmc_images_text_message_v1 msg = {TRTMC_ROLE_USER, parts, 2};
            trtmc_images_text_to_text_request_v1 req = {&msg, 1, NULL, 0};
            st = api->run(model, &req, &cfg, &result, &error);
            if (st == TRTMC_OK)
                st = api->result_view(result, &view, &error);
        }
    } else if (strcmp(mode, "video") == 0 && num_images == 0 && num_frames >= 1) {
        st = core->model_get_task_api(model, sv(TRTMC_TASK_VIDEO_TEXT_TO_TEXT), 1, 0, &header,
                                      &error);
        if (st == TRTMC_OK) {
            const trtmc_video_text_to_text_api_v1* api =
                (const trtmc_video_text_to_text_api_v1*)header;
            trtmc_video_view_v1 video;
            memset(&video, 0, sizeof(video));
            video.frames = items;
            video.frame_count = (uint64_t)num_frames;
            trtmc_video_text_part_v1 parts[2];
            memset(parts, 0, sizeof(parts));
            parts[0].kind = TRTMC_MEDIA_VIDEO;
            parts[0].content.video = video;
            parts[1].kind = TRTMC_MEDIA_TEXT;
            parts[1].content.text = sv(prompt);
            trtmc_video_text_message_v1 msg = {TRTMC_ROLE_USER, parts, 2};
            trtmc_video_text_to_text_request_v1 req = {&msg, 1, NULL, 0};
            st = api->run(model, &req, &cfg, &result, &error);
            if (st == TRTMC_OK)
                st = api->result_view(result, &view, &error);
        }
    } else if (strcmp(mode, "image_video") == 0 && num_images == 1 && num_frames >= 1) {
        st = core->model_get_task_api(model, sv(TRTMC_TASK_IMAGE_VIDEO_TEXT_TO_TEXT), 1, 0, &header,
                                      &error);
        if (st == TRTMC_OK) {
            const trtmc_image_video_text_to_text_api_v1* api =
                (const trtmc_image_video_text_to_text_api_v1*)header;
            trtmc_video_view_v1 video;
            memset(&video, 0, sizeof(video));
            video.frames = items + 1;
            video.frame_count = (uint64_t)num_frames;
            trtmc_image_video_text_part_v1 parts[3];
            memset(parts, 0, sizeof(parts));
            parts[0].kind = TRTMC_MEDIA_IMAGE;
            parts[0].content.image = items[0];
            parts[1].kind = TRTMC_MEDIA_VIDEO;
            parts[1].content.video = video;
            parts[2].kind = TRTMC_MEDIA_TEXT;
            parts[2].content.text = sv(prompt);
            trtmc_image_video_text_message_v1 msg = {TRTMC_ROLE_USER, parts, 3};
            trtmc_image_video_text_to_text_request_v1 req = {&msg, 1};
            st = api->run(model, &req, &cfg, &result, &error);
            if (st == TRTMC_OK)
                st = api->result_view(result, &view, &error);
        }
    } else {
        fprintf(stderr, "Unsupported C SDK mode or media counts: %s (%zu, %zu)\n", mode, num_images,
                num_frames);
    }

    if (st != TRTMC_OK) {
        print_error(core, error);
        rc = 1;
    } else {
        printf("{\"text\":\"");
        print_json_escaped(view.text);
        printf("\",\"token_ids\":[");
        for (uint64_t i = 0; i < view.token_ids.size; ++i)
            printf("%s%d", i ? "," : "", view.token_ids.data[i]);
        printf("]}\n");
    }

    core->result_release(result);
    core->model_release(model);

cleanup:
    for (size_t i = 0; i < total_items; ++i)
        free(buffers[i]);
    free(buffers);
    free(items);
    return rc;
}
