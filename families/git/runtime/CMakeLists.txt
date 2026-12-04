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
  add_executable(git_e2e ${PROJECT_SOURCE_DIR}/families/git/tests/cpp/e2e_consumer.cpp
    pipeline.cpp image_preprocess.cpp wordpiece_tokenizer.cpp)
  target_include_directories(git_e2e PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_include_directories(git_e2e SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
  target_link_libraries(git_e2e PRIVATE trtmc_runtime trtmc_core nlohmann_json::nlohmann_json ICU::uc)
  set_target_properties(git_e2e PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_executable(git_tokenizer ${PROJECT_SOURCE_DIR}/families/git/tests/cpp/tokenizer_consumer.cpp wordpiece_tokenizer.cpp)
  target_include_directories(git_tokenizer PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(git_tokenizer PRIVATE nlohmann_json::nlohmann_json ICU::uc)
  set_target_properties(git_tokenizer PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
endif()
