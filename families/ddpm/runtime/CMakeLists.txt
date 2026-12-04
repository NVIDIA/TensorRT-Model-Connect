# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_ddpm SHARED pipeline.cpp plugin.cpp)
target_include_directories(trtmc_model_ddpm PRIVATE
  ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_ddpm SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_ddpm PRIVATE
  trtmc_core nlohmann_json::nlohmann_json ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_ddpm PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_ddpm PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_ddpm LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  add_executable(test_ddpm_scheduler ${PROJECT_SOURCE_DIR}/families/ddpm/tests/cpp/test_scheduler.cpp)
  target_include_directories(test_ddpm_scheduler PRIVATE ${PROJECT_SOURCE_DIR})
  add_test(NAME ddpm_scheduler COMMAND test_ddpm_scheduler)

  add_executable(ddpm_e2e ${PROJECT_SOURCE_DIR}/families/ddpm/tests/cpp/e2e_consumer.cpp)
  target_include_directories(ddpm_e2e PRIVATE
    ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_link_libraries(ddpm_e2e PRIVATE trtmc_c trtmc_runtime trtmc_core nlohmann_json::nlohmann_json)
  set_target_properties(ddpm_e2e PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
endif()
