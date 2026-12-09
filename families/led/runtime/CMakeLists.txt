# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(ICU REQUIRED COMPONENTS uc)

add_library(trtmc_model_led SHARED pipeline.cpp plugin.cpp bpe_tokenizer.cpp)
target_include_directories(trtmc_model_led PRIVATE
  ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_led SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_led PRIVATE
  trtmc_core nlohmann_json::nlohmann_json ICU::uc ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_led PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_led PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_led LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  add_executable(test_led_task_binding ../tests/cpp/test_task_binding.cpp)
  target_include_directories(test_led_task_binding PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_link_libraries(test_led_task_binding PRIVATE trtmc_model_led trtmc_core)
  add_test(NAME led_task_binding COMMAND test_led_task_binding)
  set_tests_properties(led_task_binding PROPERTIES LABELS cpu)

  add_executable(test_led_sdk_cpp
    ../tests/sdk_consumer.cpp ../tests/cpp/conditioned_c.c bpe_tokenizer.cpp)
  target_include_directories(test_led_sdk_cpp PRIVATE
    ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_link_libraries(test_led_sdk_cpp PRIVATE trtmc_c nlohmann_json::nlohmann_json ICU::uc)
  set_target_properties(test_led_sdk_cpp PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
endif()
