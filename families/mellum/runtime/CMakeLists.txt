# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
find_package(ICU REQUIRED COMPONENTS uc)
add_library(trtmc_mellum_tokenizer OBJECT bpe_tokenizer.cpp)
target_include_directories(trtmc_mellum_tokenizer PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(trtmc_mellum_tokenizer PRIVATE ICU::uc nlohmann_json::nlohmann_json)
target_compile_options(trtmc_mellum_tokenizer PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_mellum_tokenizer PROPERTIES POSITION_INDEPENDENT_CODE ON)
add_library(trtmc_model_mellum SHARED plugin.cpp $<TARGET_OBJECTS:trtmc_mellum_tokenizer>)
target_include_directories(trtmc_model_mellum PRIVATE ${PROJECT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_mellum SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_mellum PRIVATE trtmc_core ICU::uc nlohmann_json::nlohmann_json ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_mellum PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_mellum PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_mellum LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  add_executable(test_mellum_tokenizer ../tests/cpp/test_tokenizer.cpp
    $<TARGET_OBJECTS:trtmc_mellum_tokenizer>)
  target_include_directories(test_mellum_tokenizer PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_mellum_tokenizer PRIVATE ICU::uc nlohmann_json::nlohmann_json)
  set_target_properties(test_mellum_tokenizer PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME test_mellum_tokenizer COMMAND test_mellum_tokenizer)
endif()
