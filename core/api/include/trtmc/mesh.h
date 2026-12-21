/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef TRTMC_MESH_H
#define TRTMC_MESH_H

#include "trtmc/types.h"

#ifdef __cplusplus
extern "C" {
#endif

#define TRTMC_TASK_TEXT_TO_MESH "text_to_mesh"
typedef struct {
    trtmc_string_view prompt;
} trtmc_text_to_mesh_request_v1;

/* All arrays borrow the result. Coordinate frame and units are family-defined. */
typedef struct {
    trtmc_f32_view vertices_xyz;      /* One row of three floats per vertex. */
    const uint32_t* triangle_indices; /* Three zero-based vertex indices per triangle. */
    uint64_t triangle_index_count;    /* Number of indices, including all three per triangle. */
    trtmc_f32_view vertex_rgb;        /* Empty or one linear RGB triplet in [0,1] per vertex. */
} trtmc_triangle_mesh_view_v1;

typedef struct {
    trtmc_api_header header;
    trtmc_status(TRTMC_CALL* run)(trtmc_model*, const trtmc_text_to_mesh_request_v1*,
                                  const trtmc_config_view_v1*, trtmc_result**, trtmc_error**);
    trtmc_status(TRTMC_CALL* result_view)(const trtmc_result*, trtmc_triangle_mesh_view_v1*,
                                          trtmc_error**);
} trtmc_text_to_mesh_api_v1;

#ifdef __cplusplus
}
#endif

#endif
