# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_kandinsky3 SHARED plugin.cpp unigram_tokenizer.cpp)
target_include_directories(trtmc_model_kandinsky3 PRIVATE
  ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_kandinsky3 SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_kandinsky3 PRIVATE trtmc_core nlohmann_json::nlohmann_json)
target_compile_options(trtmc_model_kandinsky3 PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_kandinsky3 PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}" BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_kandinsky3 LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  add_executable(test_kandinsky3_sampler ../tests/sampler_test.cpp)
  target_include_directories(test_kandinsky3_sampler PRIVATE ${PROJECT_SOURCE_DIR})
  add_test(NAME test_kandinsky3_sampler COMMAND test_kandinsky3_sampler)

  add_executable(test_kandinsky3_tokenizer ../tests/tokenizer_test.cpp unigram_tokenizer.cpp)
  target_include_directories(test_kandinsky3_tokenizer PRIVATE
    ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_link_libraries(test_kandinsky3_tokenizer PRIVATE trtmc_core nlohmann_json::nlohmann_json)
  set_target_properties(test_kandinsky3_tokenizer PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME test_kandinsky3_tokenizer COMMAND test_kandinsky3_tokenizer)
  add_executable(test_kandinsky3_contracts ../tests/contracts_test.cpp)
  target_include_directories(test_kandinsky3_contracts PRIVATE
    ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_link_libraries(test_kandinsky3_contracts PRIVATE nlohmann_json::nlohmann_json)
  add_test(NAME test_kandinsky3_contracts COMMAND test_kandinsky3_contracts)
endif()
