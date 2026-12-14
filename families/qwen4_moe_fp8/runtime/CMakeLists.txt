# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(ICU REQUIRED COMPONENTS uc i18n)
add_library(trtmc_model_qwen4_moe_fp8 SHARED
  plugin.cpp
  native_task.cpp
  native_decoder.cpp
  positions.cpp
  ngram.cpp
  lexical_table.cpp
  native_visual.cpp
  tokenizer.cpp
  sampler.cpp)
target_include_directories(trtmc_model_qwen4_moe_fp8 SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_include_directories(trtmc_model_qwen4_moe_fp8 PRIVATE
  ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_link_libraries(trtmc_model_qwen4_moe_fp8 PRIVATE
  trtmc_core nlohmann_json::nlohmann_json ICU::uc ICU::i18n ${TRTMC_CUDART_LIBRARY})
set_target_properties(trtmc_model_qwen4_moe_fp8 PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}" BUILD_RPATH "$ORIGIN" INSTALL_RPATH "$ORIGIN")
install(TARGETS trtmc_model_qwen4_moe_fp8 LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(FILES ../NOTICE DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/qwen4_moe_fp8)

if(TRTMC_BUILD_TESTS)
  add_executable(test_qwen4_moe_fp8_tokenizer_segments ../tests/test_tokenizer_segments.cpp tokenizer.cpp)
  target_include_directories(test_qwen4_moe_fp8_tokenizer_segments PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_qwen4_moe_fp8_tokenizer_segments PRIVATE nlohmann_json::nlohmann_json ICU::uc ICU::i18n)
  add_test(NAME test_qwen4_moe_fp8_tokenizer_segments COMMAND test_qwen4_moe_fp8_tokenizer_segments)

  add_executable(test_qwen4_moe_fp8_runtime_boundaries
    ../tests/test_runtime_boundaries.cpp lexical_table.cpp native_visual.cpp sampler.cpp)
  target_include_directories(test_qwen4_moe_fp8_runtime_boundaries SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
  target_include_directories(test_qwen4_moe_fp8_runtime_boundaries PRIVATE
    ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_link_libraries(test_qwen4_moe_fp8_runtime_boundaries PRIVATE trtmc_core nlohmann_json::nlohmann_json)
  add_test(NAME test_qwen4_moe_fp8_runtime_boundaries COMMAND test_qwen4_moe_fp8_runtime_boundaries)
  set_tests_properties(test_qwen4_moe_fp8_runtime_boundaries PROPERTIES
    ENVIRONMENT "TMPDIR=${CMAKE_CURRENT_BINARY_DIR}/missing-temp-directory")
endif()
