# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_vit_mae SHARED pipeline.cpp plugin.cpp image_preprocess.cpp)
target_include_directories(trtmc_model_vit_mae PRIVATE
  ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_vit_mae SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_vit_mae PRIVATE
  trtmc_core nlohmann_json::nlohmann_json ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_vit_mae PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_vit_mae PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_vit_mae LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  add_executable(vit_mae_e2e ${PROJECT_SOURCE_DIR}/families/vit_mae/tests/cpp/e2e_consumer.cpp image_preprocess.cpp)
  target_include_directories(vit_mae_e2e PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(vit_mae_e2e PRIVATE trtmc_c trtmc_core nlohmann_json::nlohmann_json)
  set_target_properties(vit_mae_e2e PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
endif()
