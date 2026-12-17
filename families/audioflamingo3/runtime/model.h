/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "trtmc/runtime/family_factory.h"

namespace trtmc::audioflamingo3 {

// Loads one Audio Flamingo 3 bundle: audio engine, decoder engine, mel filter bank and tokenizer.
ITask* create_model(const FamilyContext& context);

} // namespace trtmc::audioflamingo3
