# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_executable(test_granite_swa_runtime run_requests.cpp)
target_link_libraries(test_granite_swa_runtime PRIVATE trtmc_c nlohmann_json::nlohmann_json)
set_target_properties(test_granite_swa_runtime PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)
