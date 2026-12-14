# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_pp_ocrv5_rec SHARED pipeline.cpp plugin.cpp preprocess.cpp)
target_include_directories(trtmc_model_pp_ocrv5_rec PRIVATE
  ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_pp_ocrv5_rec SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_pp_ocrv5_rec PRIVATE
  trtmc_core nlohmann_json::nlohmann_json ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_pp_ocrv5_rec PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_pp_ocrv5_rec PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}" BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_pp_ocrv5_rec LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
if(TRTMC_BUILD_TESTS)
  add_executable(test_pp_ocrv5_rec_sdk_cpp ${PROJECT_SOURCE_DIR}/families/pp_ocrv5_rec/tests/sdk_consumer.cpp)
  target_link_libraries(test_pp_ocrv5_rec_sdk_cpp PRIVATE trtmc_c nlohmann_json::nlohmann_json)
  target_compile_options(test_pp_ocrv5_rec_sdk_cpp PRIVATE -Wall -Wextra -Wpedantic -Werror)
  set_target_properties(test_pp_ocrv5_rec_sdk_cpp PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_executable(test_pp_ocrv5_rec_preprocess_dump
    ${PROJECT_SOURCE_DIR}/families/pp_ocrv5_rec/tests/preprocess_dump.cpp preprocess.cpp)
  target_include_directories(test_pp_ocrv5_rec_preprocess_dump PRIVATE
    ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_link_libraries(test_pp_ocrv5_rec_preprocess_dump PRIVATE nlohmann_json::nlohmann_json)
  set_target_properties(test_pp_ocrv5_rec_preprocess_dump PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_dependencies(test_pp_ocrv5_rec_sdk_cpp test_pp_ocrv5_rec_preprocess_dump)
  add_executable(test_pp_ocrv5_rec_preprocess
    ${PROJECT_SOURCE_DIR}/families/pp_ocrv5_rec/tests/cpp/test_preprocess.cpp preprocess.cpp)
  target_include_directories(test_pp_ocrv5_rec_preprocess PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_compile_options(test_pp_ocrv5_rec_preprocess PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME pp_ocrv5_rec_preprocess COMMAND test_pp_ocrv5_rec_preprocess)
  set_tests_properties(pp_ocrv5_rec_preprocess PROPERTIES LABELS "cpu")
endif()
