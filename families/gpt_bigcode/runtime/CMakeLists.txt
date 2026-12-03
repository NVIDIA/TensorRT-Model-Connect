# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(ICU REQUIRED COMPONENTS uc i18n)
add_library(trtmc_model_gpt_bigcode SHARED
  engine_contract.cpp
  kv_cache.cpp
  model.cpp
  plugin.cpp
  sampler.cpp
  text_config.cpp
  tokenizer.cpp
)
target_include_directories(trtmc_model_gpt_bigcode PRIVATE
  ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_gpt_bigcode SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_gpt_bigcode PRIVATE
  trtmc_core nlohmann_json::nlohmann_json ICU::uc ICU::i18n ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_gpt_bigcode PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_gpt_bigcode PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}" BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_gpt_bigcode LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
if(TRTMC_BUILD_TESTS)
  # Host tokenizer and sampler tests.
  add_executable(test_gpt_bigcode_text_runtime
    ${PROJECT_SOURCE_DIR}/families/gpt_bigcode/tests/cpp/test_gpt_bigcode_text_runtime.cpp
    sampler.cpp
    tokenizer.cpp
  )
  target_include_directories(test_gpt_bigcode_text_runtime PRIVATE
    ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_include_directories(test_gpt_bigcode_text_runtime SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
  target_link_libraries(test_gpt_bigcode_text_runtime PRIVATE nlohmann_json::nlohmann_json ICU::uc ICU::i18n)
  target_compile_options(test_gpt_bigcode_text_runtime PRIVATE -Wall -Wextra -Wpedantic -Werror)
  set_target_properties(test_gpt_bigcode_text_runtime PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME test_gpt_bigcode_text_runtime COMMAND test_gpt_bigcode_text_runtime)
  set_tests_properties(test_gpt_bigcode_text_runtime PROPERTIES LABELS "cpu")

  # Direct public C and C++ SDK callers, run by the family E2E.
  foreach(_language IN ITEMS c cpp)
    add_executable(test_gpt_bigcode_sdk_${_language}
      ${PROJECT_SOURCE_DIR}/families/gpt_bigcode/tests/sdk_consumer.${_language}
    )
    target_link_libraries(test_gpt_bigcode_sdk_${_language} PRIVATE trtmc_c)
    target_compile_options(test_gpt_bigcode_sdk_${_language} PRIVATE -Wall -Wextra -Wpedantic -Werror)
    set_target_properties(test_gpt_bigcode_sdk_${_language} PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  endforeach()
  add_dependencies(test_gpt_bigcode_text_runtime test_gpt_bigcode_sdk_c test_gpt_bigcode_sdk_cpp)
endif()
