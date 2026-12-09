# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
find_package(ICU REQUIRED COMPONENTS uc i18n)
add_library(trtmc_model_ernie_image SHARED pipeline.cpp plugin.cpp tokenizer.cpp)
target_include_directories(trtmc_model_ernie_image PRIVATE
  ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_ernie_image SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_ernie_image PRIVATE
  trtmc_core nlohmann_json::nlohmann_json ${TRTMC_CUDART_LIBRARY} ICU::uc ICU::i18n)
target_compile_options(trtmc_model_ernie_image PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_ernie_image PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}" BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_ernie_image LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  add_executable(ernie_image_e2e ${PROJECT_SOURCE_DIR}/families/ernie_image/tests/cpp/e2e_consumer.cpp)
  target_include_directories(ernie_image_e2e PRIVATE
    ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_link_libraries(ernie_image_e2e PRIVATE trtmc_runtime trtmc_core trtmc_c nlohmann_json::nlohmann_json)
  add_executable(ernie_image_inputs
    ${PROJECT_SOURCE_DIR}/families/ernie_image/tests/cpp/inputs_consumer.cpp tokenizer.cpp)
  target_include_directories(ernie_image_inputs PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(ernie_image_inputs PRIVATE nlohmann_json::nlohmann_json ICU::uc ICU::i18n)
  set_target_properties(ernie_image_e2e ernie_image_inputs PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
endif()
