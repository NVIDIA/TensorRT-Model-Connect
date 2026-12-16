# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_executable(test_gpt_neox_japanese_runtime run_features.cpp)
target_link_libraries(test_gpt_neox_japanese_runtime PRIVATE trtmc_c nlohmann_json::nlohmann_json)
set_target_properties(test_gpt_neox_japanese_runtime PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
