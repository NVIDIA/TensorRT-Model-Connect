# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(ICU REQUIRED COMPONENTS uc i18n)
add_library(trtmc_model_nanochat SHARED plugin.cpp sampler.cpp text_config.cpp tokenizer.cpp)
target_include_directories(trtmc_model_nanochat PRIVATE
  ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_nanochat SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_nanochat PRIVATE
  trtmc_core nlohmann_json::nlohmann_json ICU::uc ICU::i18n)
target_compile_options(trtmc_model_nanochat PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_nanochat PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}" BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_nanochat LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  add_executable(test_nanochat_sdk_cpp ${PROJECT_SOURCE_DIR}/families/nanochat/tests/sdk_consumer.cpp)
  target_link_libraries(test_nanochat_sdk_cpp PRIVATE trtmc_c nlohmann_json::nlohmann_json)
  target_compile_options(test_nanochat_sdk_cpp PRIVATE -Wall -Wextra -Wpedantic -Werror)
  set_target_properties(test_nanochat_sdk_cpp PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

  add_executable(test_nanochat_tokenizer
    ${PROJECT_SOURCE_DIR}/families/nanochat/tests/tokenizer_probe.cpp tokenizer.cpp sampler.cpp)
  target_include_directories(test_nanochat_tokenizer PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_nanochat_tokenizer PRIVATE nlohmann_json::nlohmann_json ICU::uc ICU::i18n)
  target_compile_options(test_nanochat_tokenizer PRIVATE -Wall -Wextra -Wpedantic -Werror)
  set_target_properties(test_nanochat_tokenizer PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_dependencies(test_nanochat_tokenizer test_nanochat_sdk_cpp)
  add_test(NAME test_nanochat_tokenizer COMMAND test_nanochat_tokenizer)
  set_tests_properties(test_nanochat_tokenizer PROPERTIES LABELS "cpu")
endif()
