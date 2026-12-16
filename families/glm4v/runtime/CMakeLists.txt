# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
find_package(ICU REQUIRED COMPONENTS uc i18n)
add_library(trtmc_model_glm4v SHARED pipeline.cpp plugin.cpp tokenizer.cpp preprocess.cpp)
target_include_directories(trtmc_model_glm4v PRIVATE
  ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_glm4v SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_glm4v PRIVATE
  trtmc_core nlohmann_json::nlohmann_json ${TRTMC_CUDART_LIBRARY} ICU::uc ICU::i18n)
target_compile_options(trtmc_model_glm4v PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_glm4v PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_glm4v LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
if(TRTMC_BUILD_TESTS)
  add_executable(glm4v_e2e ${PROJECT_SOURCE_DIR}/families/glm4v/tests/cpp/e2e_consumer.cpp)
  target_link_libraries(glm4v_e2e PRIVATE trtmc_runtime nlohmann_json::nlohmann_json)
  add_executable(glm4v_tokenizer ${PROJECT_SOURCE_DIR}/families/glm4v/tests/cpp/tokenizer_consumer.cpp tokenizer.cpp)
  target_include_directories(glm4v_tokenizer PRIVATE
    ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_link_libraries(glm4v_tokenizer PRIVATE nlohmann_json::nlohmann_json ICU::uc ICU::i18n)
  add_executable(glm4v_preprocess ${PROJECT_SOURCE_DIR}/families/glm4v/tests/cpp/preprocess_consumer.cpp preprocess.cpp)
  target_include_directories(glm4v_preprocess PRIVATE ${PROJECT_SOURCE_DIR})
  set_target_properties(glm4v_e2e glm4v_tokenizer glm4v_preprocess PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
endif()
