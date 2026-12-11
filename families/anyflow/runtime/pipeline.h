/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "trtmc/runtime/family_factory.h"

namespace trtmc::anyflow {

ITask* make_pipeline(const FamilyContext& context, bool edit);

} // namespace trtmc::anyflow
