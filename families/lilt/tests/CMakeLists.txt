# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_executable(test_lilt_runtime cpp/test_runtime.cpp)
target_include_directories(test_lilt_runtime SYSTEM PRIVATE ${PROJECT_SOURCE_DIR}/third_party/stb)
target_link_libraries(test_lilt_runtime PRIVATE trtmc_c nlohmann_json::nlohmann_json)
set_target_properties(test_lilt_runtime PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

add_executable(test_lilt_tokenizer cpp/test_tokenizer.cpp ../runtime/document.cpp ../runtime/tokenizer.cpp)
target_include_directories(test_lilt_tokenizer PRIVATE ${PROJECT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_link_libraries(test_lilt_tokenizer PRIVATE nlohmann_json::nlohmann_json ICU::uc ICU::i18n)
set_target_properties(test_lilt_tokenizer PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
