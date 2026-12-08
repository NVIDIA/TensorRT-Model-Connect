# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(ICU REQUIRED COMPONENTS uc i18n)
set_source_files_properties(prepare.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
add_library(trtmc_model_cohere_compass SHARED pipeline.cpp plugin.cpp prepare.cpp tokenizer.cpp)
target_include_directories(trtmc_model_cohere_compass PRIVATE
  ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_cohere_compass SYSTEM PRIVATE
  ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_cohere_compass PRIVATE
  trtmc_core nlohmann_json::nlohmann_json ICU::uc ICU::i18n)
target_compile_options(trtmc_model_cohere_compass PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_cohere_compass PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}" BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_cohere_compass LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  add_executable(test_cohere_compass_prepare ../tests/cpp/test_prepare.cpp prepare.cpp)
  target_include_directories(test_cohere_compass_prepare PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  add_test(NAME test_cohere_compass_prepare COMMAND test_cohere_compass_prepare)
  set_tests_properties(test_cohere_compass_prepare PROPERTIES LABELS "cpu")
endif()
