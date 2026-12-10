# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
find_package(ICU REQUIRED COMPONENTS uc i18n)
add_library(trtmc_model_flint SHARED plugin.cpp pipeline.cpp continuation.cpp bpe_tokenizer.cpp sampler.cpp)
target_include_directories(trtmc_model_flint PRIVATE
  ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_flint SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_flint PRIVATE trtmc_core nlohmann_json::nlohmann_json
  ${TRTMC_CUDART_LIBRARY} ${CMAKE_DL_LIBS} ICU::uc ICU::i18n)
target_compile_options(trtmc_model_flint PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_flint PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}" BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_flint LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  add_executable(flint_sdk_check ../tests/cpp/sdk_check.cpp ../tests/cpp/sdk_check.c)
  target_link_libraries(flint_sdk_check PRIVATE trtmc_c nlohmann_json::nlohmann_json)
  set_target_properties(flint_sdk_check PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED YES C_EXTENSIONS OFF
    CXX_STANDARD 17 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS OFF RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  target_compile_options(flint_sdk_check PRIVATE -Wall -Wextra -Werror -pedantic)
  add_executable(test_flint_continuation ../tests/cpp/test_continuation.cpp)
  target_include_directories(test_flint_continuation PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_link_libraries(test_flint_continuation PRIVATE trtmc_model_flint)
  add_test(NAME test_flint_continuation COMMAND test_flint_continuation)
  set_tests_properties(test_flint_continuation PROPERTIES LABELS cpu)
  add_executable(flint_tokenizer_probe ../tests/cpp/tokenizer_probe.cpp)
  target_include_directories(flint_tokenizer_probe PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(flint_tokenizer_probe PRIVATE trtmc_model_flint nlohmann_json::nlohmann_json)
  set_target_properties(flint_tokenizer_probe PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_executable(test_flint_tokenizer ../tests/cpp/test_tokenizer.cpp)
  target_include_directories(test_flint_tokenizer PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_flint_tokenizer PRIVATE trtmc_model_flint nlohmann_json::nlohmann_json)
  target_compile_options(test_flint_tokenizer PRIVATE -Wall -Wextra -Wpedantic)
  set_target_properties(test_flint_tokenizer PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME flint_tokenizer COMMAND test_flint_tokenizer)
  add_executable(flint_logits_trace ../tests/cpp/logits_trace.cpp)
  target_include_directories(flint_logits_trace PRIVATE
    ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_link_libraries(flint_logits_trace PRIVATE
    trtmc_runtime trtmc_model_flint nlohmann_json::nlohmann_json)
  set_target_properties(flint_logits_trace PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  set_target_properties(flint_logits_trace PROPERTIES BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
  # Keep the tokenizer and logits probes available alongside the native tests.
  add_dependencies(test_flint_tokenizer flint_tokenizer_probe flint_logits_trace flint_sdk_check)
  add_dependencies(test_flint_continuation flint_sdk_check)
  install(TARGETS flint_logits_trace RUNTIME DESTINATION ${CMAKE_INSTALL_LIBDIR})
endif()
