# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(ICU REQUIRED COMPONENTS uc)

add_library(trtmc_model_git SHARED pipeline.cpp plugin.cpp image_preprocess.cpp wordpiece_tokenizer.cpp)
target_include_directories(trtmc_model_git PRIVATE
  ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_git SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_git PRIVATE trtmc_core nlohmann_json::nlohmann_json ICU::uc ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_git PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_git PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_git LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  add_executable(test_git_task_contract ../tests/cpp/test_task_contract.cpp)
  target_include_directories(test_git_task_contract PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_link_libraries(test_git_task_contract PRIVATE trtmc_model_git trtmc_core nlohmann_json::nlohmann_json)
  set_target_properties(test_git_task_contract PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME git_task_contract COMMAND test_git_task_contract)
  set_tests_properties(git_task_contract PROPERTIES LABELS cpu)

  add_executable(test_git_sdk_cpp ../tests/sdk_consumer.cpp ../tests/cpp/caption_c.c)
  target_link_libraries(test_git_sdk_cpp PRIVATE trtmc_c nlohmann_json::nlohmann_json)
  set_target_properties(test_git_sdk_cpp PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_executable(git_tokenizer ${PROJECT_SOURCE_DIR}/families/git/tests/cpp/tokenizer_consumer.cpp wordpiece_tokenizer.cpp)
  target_include_directories(git_tokenizer PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(git_tokenizer PRIVATE nlohmann_json::nlohmann_json ICU::uc)
  set_target_properties(git_tokenizer PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_dependencies(test_git_task_contract test_git_sdk_cpp git_tokenizer)
endif()
