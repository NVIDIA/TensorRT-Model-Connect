# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
add_library(trtmc_model_bros SHARED pipeline.cpp plugin.cpp)
target_include_directories(trtmc_model_bros PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_bros SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_bros PRIVATE trtmc_core nlohmann_json::nlohmann_json ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_bros PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_bros PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_bros LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
if(TRTMC_BUILD_TESTS)
  add_executable(test_bros_task_contract ../tests/cpp/test_task_contract.cpp)
  target_include_directories(test_bros_task_contract PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_bros_task_contract PRIVATE trtmc_model_bros trtmc_core)
  add_test(NAME bros_task_contract COMMAND test_bros_task_contract)
  set_tests_properties(bros_task_contract PROPERTIES LABELS cpu)

  add_executable(test_bros_sdk_cpp ../tests/sdk_consumer.cpp ../tests/cpp/verify_sdk.c)
  target_link_libraries(test_bros_sdk_cpp PRIVATE trtmc_c nlohmann_json::nlohmann_json)
  set_target_properties(test_bros_sdk_cpp PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
endif()
