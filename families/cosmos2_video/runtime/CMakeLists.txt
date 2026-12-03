# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
add_library(trtmc_model_cosmos2_video SHARED plugin.cpp unigram_tokenizer.cpp)
target_include_directories(trtmc_model_cosmos2_video PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_cosmos2_video SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_cosmos2_video PRIVATE trtmc_core nlohmann_json::nlohmann_json ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_cosmos2_video PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_cosmos2_video PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}" BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_cosmos2_video LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
if(TRTMC_BUILD_TESTS)
  add_subdirectory(../tests "${CMAKE_CURRENT_BINARY_DIR}/tests")
  add_executable(test_cosmos2_video_sdk_cpp
    ${PROJECT_SOURCE_DIR}/families/cosmos2_video/tests/sdk_consumer.cpp)
  target_link_libraries(test_cosmos2_video_sdk_cpp PRIVATE trtmc_c)
  set_target_properties(test_cosmos2_video_sdk_cpp PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
endif()
