# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_executable(test_efficientloftr_runtime run_matching.cpp)
target_include_directories(test_efficientloftr_runtime SYSTEM PRIVATE "${PROJECT_SOURCE_DIR}/third_party/stb")
target_link_libraries(test_efficientloftr_runtime PRIVATE trtmc_c nlohmann_json::nlohmann_json)
set_target_properties(test_efficientloftr_runtime PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
