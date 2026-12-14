# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_mamba2 SHARED plugin.cpp tokenizer.cpp)
target_include_directories(trtmc_model_mamba2 PRIVATE ${PROJECT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_mamba2 SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_mamba2 PRIVATE
  trtmc_core nlohmann_json::nlohmann_json ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_mamba2 PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_mamba2 PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}" BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_mamba2 LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  add_executable(test_mamba2_tokenizer ../tests/cpp/tokenizer_check.cpp tokenizer.cpp)
  target_include_directories(test_mamba2_tokenizer PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_mamba2_tokenizer PRIVATE nlohmann_json::nlohmann_json)
  target_compile_options(test_mamba2_tokenizer PRIVATE -Wall -Wextra -Wpedantic)

  add_executable(test_mamba2_sdk_c ../tests/sdk_consumer.c)
  target_link_libraries(test_mamba2_sdk_c PRIVATE trtmc_c m)

  add_executable(test_mamba2_sdk_cpp ../tests/sdk_consumer.cpp)
  target_link_libraries(test_mamba2_sdk_cpp PRIVATE trtmc_c)

  add_dependencies(test_mamba2_tokenizer test_mamba2_sdk_c test_mamba2_sdk_cpp)
  add_test(NAME test_mamba2_tokenizer COMMAND test_mamba2_tokenizer)
  set_target_properties(test_mamba2_tokenizer test_mamba2_sdk_c test_mamba2_sdk_cpp PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
endif()
