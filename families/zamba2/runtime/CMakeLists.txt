# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_zamba2 SHARED plugin.cpp state_cache.cpp tokenizer.cpp)
target_include_directories(trtmc_model_zamba2 PRIVATE ${PROJECT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_zamba2 SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_zamba2 PRIVATE
  trtmc_core nlohmann_json::nlohmann_json ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_zamba2 PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_zamba2 PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}" BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_zamba2 LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  add_executable(test_zamba2_tokenizer ../tests/cpp/tokenizer_check.cpp tokenizer.cpp)
  target_include_directories(test_zamba2_tokenizer PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_zamba2_tokenizer PRIVATE nlohmann_json::nlohmann_json)
  target_compile_options(test_zamba2_tokenizer PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME test_zamba2_tokenizer COMMAND test_zamba2_tokenizer)

  add_executable(test_zamba2_sdk_c ../tests/sdk_consumer.c)
  target_link_libraries(test_zamba2_sdk_c PRIVATE trtmc_c m)

  add_executable(test_zamba2_sdk_cpp ../tests/sdk_consumer.cpp)
  target_link_libraries(test_zamba2_sdk_cpp PRIVATE trtmc_c)

  add_dependencies(test_zamba2_tokenizer test_zamba2_sdk_c test_zamba2_sdk_cpp)
  set_target_properties(test_zamba2_tokenizer test_zamba2_sdk_c test_zamba2_sdk_cpp PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
endif()
