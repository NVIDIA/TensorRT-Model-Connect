# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_unispeech_sat SHARED plugin.cpp)
target_include_directories(trtmc_model_unispeech_sat PRIVATE ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_link_libraries(trtmc_model_unispeech_sat PRIVATE trtmc_core nlohmann_json::nlohmann_json)
target_compile_options(trtmc_model_unispeech_sat PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_unispeech_sat PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    BUILD_RPATH "\$ORIGIN"
    INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_unispeech_sat LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
    add_executable(test_unispeech_sat_sdk_cpp ${PROJECT_SOURCE_DIR}/families/unispeech_sat/tests/sdk_consumer.cpp)
    target_link_libraries(test_unispeech_sat_sdk_cpp PRIVATE trtmc_c nlohmann_json::nlohmann_json)
    set_target_properties(test_unispeech_sat_sdk_cpp PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
endif()
