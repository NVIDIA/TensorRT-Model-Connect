# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_minicpm3 SHARED pipeline.cpp plugin.cpp bpe_tokenizer.cpp)
target_include_directories(trtmc_model_minicpm3 PRIVATE
  ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_minicpm3 SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_minicpm3 PRIVATE
  trtmc_core nlohmann_json::nlohmann_json ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_minicpm3 PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_minicpm3 PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_minicpm3 LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  add_executable(minicpm3_tokenizer
    ${PROJECT_SOURCE_DIR}/families/minicpm3/tests/cpp/tokenizer_consumer.cpp bpe_tokenizer.cpp)
  target_include_directories(minicpm3_tokenizer PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(minicpm3_tokenizer PRIVATE trtmc_c nlohmann_json::nlohmann_json)
  set_target_properties(minicpm3_tokenizer PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

  add_executable(test_minicpm3_task_contract ../tests/cpp/test_task_contract.cpp)
  target_include_directories(test_minicpm3_task_contract PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_minicpm3_task_contract PRIVATE trtmc_model_minicpm3 trtmc_core)
  add_test(NAME minicpm3_task_contract COMMAND test_minicpm3_task_contract)
  set_tests_properties(minicpm3_task_contract PROPERTIES LABELS cpu)

  foreach(_language IN ITEMS c cpp)
    add_executable(test_minicpm3_sdk_${_language} ../tests/sdk_consumer.${_language})
    target_link_libraries(test_minicpm3_sdk_${_language} PRIVATE trtmc_c)
    set_target_properties(test_minicpm3_sdk_${_language} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  endforeach()
  target_link_libraries(test_minicpm3_sdk_cpp PRIVATE nlohmann_json::nlohmann_json)
  add_dependencies(test_minicpm3_sdk_cpp minicpm3_tokenizer)
  add_dependencies(trtmc_model_minicpm3 test_minicpm3_sdk_c test_minicpm3_sdk_cpp)
endif()
