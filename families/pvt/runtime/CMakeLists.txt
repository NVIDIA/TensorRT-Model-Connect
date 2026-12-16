# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_pvt SHARED pipeline.cpp plugin.cpp image_preprocess.cpp)
target_include_directories(trtmc_model_pvt PRIVATE
  ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_pvt SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_pvt PRIVATE
  trtmc_core nlohmann_json::nlohmann_json ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_pvt PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_pvt PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_pvt LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  add_executable(test_pvt_preprocess ${PROJECT_SOURCE_DIR}/families/pvt/tests/cpp/test_image_preprocess.cpp)
  target_include_directories(test_pvt_preprocess PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_pvt_preprocess PRIVATE trtmc_model_pvt)
  add_test(NAME pvt_preprocess COMMAND test_pvt_preprocess)

  add_executable(pvt_e2e ${PROJECT_SOURCE_DIR}/families/pvt/tests/cpp/e2e_consumer.cpp)
  target_include_directories(pvt_e2e PRIVATE
    ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_link_libraries(pvt_e2e PRIVATE trtmc_runtime trtmc_core trtmc_model_pvt nlohmann_json::nlohmann_json)
  set_target_properties(pvt_e2e PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
endif()
