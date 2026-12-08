# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(ICU REQUIRED COMPONENTS uc i18n)
add_library(trtmc_model_deepseek_vl SHARED image.cpp tokenizer.cpp pipeline.cpp plugin.cpp runtime_config.cpp)
target_include_directories(trtmc_model_deepseek_vl PRIVATE
  ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_deepseek_vl SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_deepseek_vl PRIVATE
  trtmc_core nlohmann_json::nlohmann_json ICU::uc ICU::i18n)
target_compile_options(trtmc_model_deepseek_vl PRIVATE -Wall -Wextra -Wpedantic -ffp-contract=off)
set_target_properties(trtmc_model_deepseek_vl PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}" BUILD_RPATH "$ORIGIN" INSTALL_RPATH "$ORIGIN")
install(TARGETS trtmc_model_deepseek_vl LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../tests/cpp" "${CMAKE_CURRENT_BINARY_DIR}/tests")
  add_executable(test_deepseek_vl_sdk_c ../tests/sdk_consumer.c)
  add_executable(test_deepseek_vl_sdk_cpp ../tests/sdk_consumer.cpp)
  target_include_directories(test_deepseek_vl_sdk_c PRIVATE
    ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/api/include)
  target_include_directories(test_deepseek_vl_sdk_cpp PRIVATE
    ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/api/include)
  target_link_libraries(test_deepseek_vl_sdk_c PRIVATE trtmc_c deepseek_vl_test_image_io)
  target_link_libraries(test_deepseek_vl_sdk_cpp PRIVATE
    trtmc_c deepseek_vl_test_image_io nlohmann_json::nlohmann_json)
  set_target_properties(test_deepseek_vl_sdk_c test_deepseek_vl_sdk_cpp
    PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

endif()
