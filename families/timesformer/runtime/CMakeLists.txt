# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_timesformer SHARED pipeline.cpp plugin.cpp preprocess.cpp)
target_include_directories(trtmc_model_timesformer PRIVATE
  ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_timesformer SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_timesformer PRIVATE trtmc_core nlohmann_json::nlohmann_json ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_timesformer PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_timesformer PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_timesformer LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

install(FILES ../NOTICE DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/timesformer)

if(TRTMC_BUILD_TESTS)
  add_executable(test_timesformer_preprocess ../tests/cpp/test_preprocess.cpp preprocess.cpp)
  target_include_directories(test_timesformer_preprocess PRIVATE
    ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  set_target_properties(test_timesformer_preprocess PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME timesformer_preprocess COMMAND test_timesformer_preprocess)

  add_executable(test_timesformer_bundle_config ../tests/cpp/test_bundle_config.cpp)
  target_include_directories(test_timesformer_bundle_config PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_timesformer_bundle_config PRIVATE nlohmann_json::nlohmann_json)
  add_test(NAME timesformer_bundle_config COMMAND test_timesformer_bundle_config)
endif()
