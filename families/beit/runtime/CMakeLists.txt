# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_beit SHARED image_preprocess.cpp pipeline.cpp plugin.cpp)
target_include_directories(trtmc_model_beit PRIVATE
  ${PROJECT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_beit SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_beit PRIVATE trtmc_core nlohmann_json::nlohmann_json)
target_compile_options(trtmc_model_beit PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>")
set_source_files_properties(image_preprocess.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
set_target_properties(trtmc_model_beit PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_beit LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(FILES ${PROJECT_SOURCE_DIR}/families/beit/NOTICE
  DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/beit
)

if(TRTMC_BUILD_TESTS)
  add_executable(test_beit_image_preprocess ../tests/cpp/test_image_preprocess.cpp)
  target_include_directories(test_beit_image_preprocess PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_beit_image_preprocess PRIVATE trtmc_model_beit)
  add_test(NAME beit_image_preprocess COMMAND test_beit_image_preprocess)
  set_tests_properties(beit_image_preprocess PROPERTIES LABELS "cpu")
endif()
