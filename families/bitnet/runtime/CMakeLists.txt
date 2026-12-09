# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(ICU REQUIRED COMPONENTS uc i18n)

add_library(trtmc_model_bitnet SHARED pipeline.cpp plugin.cpp bpe_tokenizer.cpp)
target_include_directories(trtmc_model_bitnet PRIVATE
  ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_bitnet SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_bitnet PRIVATE
  trtmc_core nlohmann_json::nlohmann_json ICU::uc ICU::i18n ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_bitnet PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_bitnet PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_bitnet LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  add_executable(bitnet_tokenizer
    ${PROJECT_SOURCE_DIR}/families/bitnet/tests/cpp/tokenizer_consumer.cpp bpe_tokenizer.cpp)
  target_include_directories(bitnet_tokenizer PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(bitnet_tokenizer PRIVATE nlohmann_json::nlohmann_json ICU::uc ICU::i18n)
  set_target_properties(bitnet_tokenizer PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

  add_executable(test_bitnet_task_contract ../tests/cpp/test_task_contract.cpp)
  target_include_directories(test_bitnet_task_contract PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_bitnet_task_contract PRIVATE trtmc_model_bitnet trtmc_core)
  add_test(NAME bitnet_task_contract COMMAND test_bitnet_task_contract)
  set_tests_properties(bitnet_task_contract PROPERTIES LABELS cpu)

  foreach(_language IN ITEMS c cpp)
    add_executable(test_bitnet_sdk_${_language}
      ${PROJECT_SOURCE_DIR}/families/bitnet/tests/sdk_consumer.${_language})
    target_link_libraries(test_bitnet_sdk_${_language} PRIVATE trtmc_c)
    set_target_properties(test_bitnet_sdk_${_language} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  endforeach()
  target_link_libraries(test_bitnet_sdk_cpp PRIVATE nlohmann_json::nlohmann_json)
endif()
