# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_jetmoe SHARED kv_cache.cpp plugin.cpp tokenizer.cpp)
target_include_directories(trtmc_model_jetmoe PRIVATE ${PROJECT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_jetmoe SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_jetmoe PRIVATE
  trtmc_core nlohmann_json::nlohmann_json ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_jetmoe PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_jetmoe PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}" BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_jetmoe LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  add_executable(test_jetmoe_tokenizer_check ../tests/cpp/tokenizer_check.cpp tokenizer.cpp)
  target_include_directories(test_jetmoe_tokenizer_check PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_jetmoe_tokenizer_check PRIVATE nlohmann_json::nlohmann_json)
  add_executable(test_jetmoe_sdk_cpp ../tests/sdk_consumer.cpp)
  target_link_libraries(test_jetmoe_sdk_cpp PRIVATE trtmc_c nlohmann_json::nlohmann_json)
  add_dependencies(test_jetmoe_sdk_cpp test_jetmoe_tokenizer_check)
  set_target_properties(test_jetmoe_tokenizer_check test_jetmoe_sdk_cpp PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
endif()
