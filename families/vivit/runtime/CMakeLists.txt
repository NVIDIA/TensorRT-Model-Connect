# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
add_library(trtmc_model_vivit SHARED pipeline.cpp plugin.cpp image_preprocess.cpp)
target_include_directories(trtmc_model_vivit PRIVATE
  ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_vivit SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_vivit PRIVATE trtmc_core nlohmann_json::nlohmann_json ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_vivit PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_vivit PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_vivit LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
if(TRTMC_BUILD_TESTS)
  add_executable(vivit_e2e ${PROJECT_SOURCE_DIR}/families/vivit/tests/cpp/e2e_consumer.cpp)
  target_sources(vivit_e2e PRIVATE image_preprocess.cpp)
  target_include_directories(vivit_e2e PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(vivit_e2e PRIVATE trtmc_runtime nlohmann_json::nlohmann_json)
  set_target_properties(vivit_e2e PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
endif()
