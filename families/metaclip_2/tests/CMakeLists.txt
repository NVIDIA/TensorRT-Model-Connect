# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_executable(metaclip_2_decode_fixture
  cpp/decode_fixture.cpp
)
target_include_directories(metaclip_2_decode_fixture SYSTEM PRIVATE
  ${PROJECT_SOURCE_DIR}/third_party/stb
)
set_target_properties(metaclip_2_decode_fixture PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)

add_executable(test_metaclip_2_host
  cpp/test_host.cpp
)
target_include_directories(test_metaclip_2_host PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(test_metaclip_2_host PRIVATE trtmc_model_metaclip_2)
add_test(NAME metaclip_2_host COMMAND test_metaclip_2_host)
