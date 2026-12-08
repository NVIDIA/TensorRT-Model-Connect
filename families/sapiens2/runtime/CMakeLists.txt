# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
add_library(trtmc_model_sapiens2 SHARED pipeline.cpp plugin.cpp image_preprocess.cpp)
target_include_directories(trtmc_model_sapiens2 PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_sapiens2 SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_sapiens2 PRIVATE trtmc_core nlohmann_json::nlohmann_json ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_sapiens2 PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_sapiens2 PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}" BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_sapiens2 LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
if(TRTMC_BUILD_TESTS)
  add_executable(sapiens2_e2e ${PROJECT_SOURCE_DIR}/families/sapiens2/tests/cpp/e2e_consumer.cpp)
  target_link_libraries(sapiens2_e2e PRIVATE trtmc_runtime nlohmann_json::nlohmann_json)
  set_target_properties(sapiens2_e2e PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

  add_executable(sapiens2_frontend ${PROJECT_SOURCE_DIR}/families/sapiens2/tests/cpp/frontend_consumer.cpp image_preprocess.cpp)
  target_include_directories(sapiens2_frontend PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(sapiens2_frontend PRIVATE nlohmann_json::nlohmann_json)
  set_target_properties(sapiens2_frontend PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
endif()
