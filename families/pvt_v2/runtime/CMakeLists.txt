# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_pvt_v2 SHARED pipeline.cpp plugin.cpp image_preprocess.cpp)
set_source_files_properties(image_preprocess.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
target_include_directories(trtmc_model_pvt_v2 PRIVATE
  ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_pvt_v2 SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_pvt_v2 PRIVATE
  trtmc_core nlohmann_json::nlohmann_json ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_pvt_v2 PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_pvt_v2 PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_pvt_v2 LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(FILES ${PROJECT_SOURCE_DIR}/families/pvt_v2/NOTICE
  DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/pvt_v2)

if(TRTMC_BUILD_TESTS)
  add_executable(test_pvt_v2_preprocess ${PROJECT_SOURCE_DIR}/families/pvt_v2/tests/cpp/test_image_preprocess.cpp)
  target_include_directories(test_pvt_v2_preprocess PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_pvt_v2_preprocess PRIVATE trtmc_model_pvt_v2)
  add_test(NAME pvt_v2_preprocess COMMAND test_pvt_v2_preprocess)

endif()
