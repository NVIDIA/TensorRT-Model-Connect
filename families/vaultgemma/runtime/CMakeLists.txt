# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_vaultgemma SHARED kv_cache.cpp plugin.cpp tokenizer.cpp)
target_include_directories(trtmc_model_vaultgemma PRIVATE ${PROJECT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_vaultgemma SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_vaultgemma PRIVATE
  trtmc_core nlohmann_json::nlohmann_json ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_vaultgemma PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_vaultgemma PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}" BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_vaultgemma LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  add_executable(test_vaultgemma_tokenizer_probe ../tests/cpp/tokenizer_probe.cpp tokenizer.cpp)
  target_include_directories(test_vaultgemma_tokenizer_probe PRIVATE ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_link_libraries(test_vaultgemma_tokenizer_probe PRIVATE
    nlohmann_json::nlohmann_json)
  add_executable(test_vaultgemma_sdk_cpp ../tests/cpp/run_text.cpp)
  target_link_libraries(test_vaultgemma_sdk_cpp PRIVATE trtmc_c nlohmann_json::nlohmann_json)
  add_dependencies(test_vaultgemma_tokenizer_probe test_vaultgemma_sdk_cpp)
  add_test(NAME test_vaultgemma_tokenizer_probe
    COMMAND test_vaultgemma_tokenizer_probe --self-test)
  set_tests_properties(test_vaultgemma_tokenizer_probe PROPERTIES LABELS "cpu")
  set_target_properties(test_vaultgemma_sdk_cpp test_vaultgemma_tokenizer_probe PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
endif()
