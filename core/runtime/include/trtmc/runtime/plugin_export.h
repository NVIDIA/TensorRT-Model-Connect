/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

// Visibility of the C entry points that backend/family DSOs expose by name
// (trtmc_create_backend, trtmc_create_family, ...). Windows DLLs export nothing by default.
#ifdef _WIN32
#define TRTMC_PLUGIN_EXPORT __declspec(dllexport)
#else
#define TRTMC_PLUGIN_EXPORT __attribute__((visibility("default")))
#endif
