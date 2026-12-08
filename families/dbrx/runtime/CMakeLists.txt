# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(ICU REQUIRED COMPONENTS uc i18n)
add_library(trtmc_model_dbrx SHARED kv_cache.cpp plugin.cpp tokenizer.cpp)
target_include_directories(trtmc_model_dbrx PRIVATE ${PROJECT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_dbrx SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_dbrx PRIVATE
  trtmc_core nlohmann_json::nlohmann_json ICU::uc ICU::i18n ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_dbrx PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_dbrx PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}" BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_dbrx LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  add_executable(test_dbrx_tokenizer_check ../tests/cpp/tokenizer_check.cpp tokenizer.cpp)
  target_include_directories(test_dbrx_tokenizer_check PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_dbrx_tokenizer_check PRIVATE
    nlohmann_json::nlohmann_json ICU::uc ICU::i18n)
  add_executable(test_dbrx_sdk_c ../tests/sdk_consumer.c)
  target_link_libraries(test_dbrx_sdk_c PRIVATE trtmc_c m)
  add_executable(test_dbrx_sdk_cpp ../tests/sdk_consumer.cpp)
  target_link_libraries(test_dbrx_sdk_cpp PRIVATE trtmc_c)
  add_dependencies(test_dbrx_tokenizer_check test_dbrx_sdk_c test_dbrx_sdk_cpp)
  add_test(NAME test_dbrx_tokenizer_check COMMAND test_dbrx_tokenizer_check)
  set_target_properties(test_dbrx_tokenizer_check test_dbrx_sdk_c test_dbrx_sdk_cpp PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
endif()
