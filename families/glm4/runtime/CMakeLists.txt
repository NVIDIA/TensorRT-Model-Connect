# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(ICU REQUIRED COMPONENTS uc i18n)
add_library(trtmc_model_glm4 SHARED
  kv_cache.cpp
  model.cpp
  plugin.cpp
  sampler.cpp
  tokenizer.cpp
)
target_include_directories(trtmc_model_glm4 PRIVATE
  ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_glm4 SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_glm4 PRIVATE
  trtmc_core nlohmann_json::nlohmann_json ICU::uc ICU::i18n ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_glm4 PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_glm4 PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}" BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_glm4 LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  add_executable(test_glm4_tokenizer
    ${PROJECT_SOURCE_DIR}/families/glm4/tests/cpp/test_glm4_tokenizer.cpp tokenizer.cpp)
  target_include_directories(test_glm4_tokenizer PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_glm4_tokenizer PRIVATE
    nlohmann_json::nlohmann_json ICU::uc ICU::i18n)
  target_compile_options(test_glm4_tokenizer PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME test_glm4_tokenizer COMMAND test_glm4_tokenizer)

  add_executable(test_glm4_sampler
    ${PROJECT_SOURCE_DIR}/families/glm4/tests/cpp/test_glm4_sampler.cpp sampler.cpp)
  target_include_directories(test_glm4_sampler PRIVATE ${PROJECT_SOURCE_DIR})
  target_compile_options(test_glm4_sampler PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME test_glm4_sampler COMMAND test_glm4_sampler)
endif()
