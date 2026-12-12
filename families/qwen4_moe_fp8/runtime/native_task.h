/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "trtmc/runtime/family_factory.h"
namespace trtmc::qwen4_moe_fp8 {
ITask* create_native(const FamilyContext& context);
}
