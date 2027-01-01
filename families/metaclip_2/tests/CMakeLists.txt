# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_executable(test_metaclip_2_host
  cpp/test_host.cpp
)
target_include_directories(test_metaclip_2_host PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(test_metaclip_2_host PRIVATE trtmc_model_metaclip_2)
add_test(NAME metaclip_2_host COMMAND test_metaclip_2_host)
