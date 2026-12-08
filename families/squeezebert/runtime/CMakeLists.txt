# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(ICU REQUIRED COMPONENTS uc)

add_library(trtmc_model_squeezebert SHARED pipeline.cpp plugin.cpp tokenizer.cpp)
target_include_directories(trtmc_model_squeezebert PRIVATE
  ${PROJECT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_squeezebert SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_squeezebert PRIVATE
  trtmc_core nlohmann_json::nlohmann_json ICU::uc ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_squeezebert PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_squeezebert PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_squeezebert LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  add_executable(test_squeezebert_tokenizer
    ${PROJECT_SOURCE_DIR}/families/squeezebert/tests/cpp/test_tokenizer.cpp
    tokenizer.cpp)
  target_include_directories(test_squeezebert_tokenizer PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_squeezebert_tokenizer PRIVATE nlohmann_json::nlohmann_json ICU::uc)
  target_compile_options(test_squeezebert_tokenizer PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME squeezebert_tokenizer COMMAND test_squeezebert_tokenizer)
endif()
