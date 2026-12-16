# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(ICU REQUIRED COMPONENTS uc i18n)

add_library(trtmc_model_falcon_h1 SHARED pipeline.cpp plugin.cpp bpe_tokenizer.cpp)
target_include_directories(trtmc_model_falcon_h1 PRIVATE
  ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_falcon_h1 SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_falcon_h1 PRIVATE
  trtmc_core nlohmann_json::nlohmann_json ICU::uc ICU::i18n ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_falcon_h1 PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_falcon_h1 PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_falcon_h1 LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  add_executable(falcon_h1_tokenizer
    ${PROJECT_SOURCE_DIR}/families/falcon_h1/tests/cpp/tokenizer_consumer.cpp bpe_tokenizer.cpp)
  target_include_directories(falcon_h1_tokenizer PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(falcon_h1_tokenizer PRIVATE trtmc_core nlohmann_json::nlohmann_json ICU::uc ICU::i18n)
  set_target_properties(falcon_h1_tokenizer PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

  add_executable(test_falcon_h1_task_contract ../tests/cpp/test_task_contract.cpp)
  target_include_directories(test_falcon_h1_task_contract PRIVATE
    ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_include_directories(test_falcon_h1_task_contract SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
  target_link_libraries(test_falcon_h1_task_contract PRIVATE trtmc_model_falcon_h1 trtmc_core)
  target_compile_options(test_falcon_h1_task_contract PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME falcon_h1_task_contract COMMAND test_falcon_h1_task_contract)
  set_tests_properties(falcon_h1_task_contract PROPERTIES LABELS cpu)
  add_executable(test_falcon_h1_sdk_cpp ../tests/sdk_consumer.cpp)
  target_link_libraries(test_falcon_h1_sdk_cpp PRIVATE trtmc_c nlohmann_json::nlohmann_json)
  set_target_properties(test_falcon_h1_sdk_cpp PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_executable(test_falcon_h1_sdk_c ../tests/sdk_consumer.c)
  target_link_libraries(test_falcon_h1_sdk_c PRIVATE trtmc_c)
  target_compile_options(test_falcon_h1_sdk_c PRIVATE -Wall -Wextra -Wpedantic -Werror)
  set_target_properties(test_falcon_h1_sdk_c PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_dependencies(test_falcon_h1_sdk_cpp test_falcon_h1_sdk_c falcon_h1_tokenizer)
endif()
