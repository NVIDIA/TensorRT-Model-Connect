# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_ernie4_5 SHARED pipeline.cpp plugin.cpp bpe_tokenizer.cpp)
target_include_directories(trtmc_model_ernie4_5 PRIVATE
  ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_ernie4_5 SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_ernie4_5 PRIVATE
  trtmc_core nlohmann_json::nlohmann_json ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_ernie4_5 PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_ernie4_5 PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_ernie4_5 LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  add_executable(test_ernie4_5_sdk_cpp
    ${PROJECT_SOURCE_DIR}/families/ernie4_5/tests/sdk_consumer.cpp
    ${PROJECT_SOURCE_DIR}/families/ernie4_5/tests/cpp/continuation_c.c bpe_tokenizer.cpp)
  target_include_directories(test_ernie4_5_sdk_cpp PRIVATE
    ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_link_libraries(test_ernie4_5_sdk_cpp PRIVATE trtmc_c nlohmann_json::nlohmann_json)
  set_target_properties(test_ernie4_5_sdk_cpp PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_dependencies(trtmc_model_ernie4_5 test_ernie4_5_sdk_cpp)
  add_executable(test_ernie4_5_task_binding ../tests/cpp/test_task_binding.cpp)
  target_include_directories(test_ernie4_5_task_binding PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_ernie4_5_task_binding PRIVATE trtmc_model_ernie4_5 trtmc_core)
  add_test(NAME ernie4_5_task_binding COMMAND test_ernie4_5_task_binding)
  set_tests_properties(ernie4_5_task_binding PROPERTIES LABELS cpu)
endif()
