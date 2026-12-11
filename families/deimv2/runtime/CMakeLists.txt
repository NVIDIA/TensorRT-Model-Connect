# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_deimv2 SHARED pipeline.cpp plugin.cpp preprocess.cpp box_decode.cpp)
target_include_directories(trtmc_model_deimv2 PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_deimv2 SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_deimv2 PRIVATE trtmc_core nlohmann_json::nlohmann_json ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_deimv2 PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_deimv2 PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}" BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_deimv2 LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
if(TRTMC_BUILD_TESTS)
  add_executable(test_deimv2_sdk_cpp ${PROJECT_SOURCE_DIR}/families/deimv2/tests/sdk_consumer.cpp)
  target_link_libraries(test_deimv2_sdk_cpp PRIVATE trtmc_c nlohmann_json::nlohmann_json)
  target_compile_options(test_deimv2_sdk_cpp PRIVATE -Wall -Wextra -Wpedantic -Werror)
  set_target_properties(test_deimv2_sdk_cpp PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_executable(test_deimv2_preprocess_decode ${PROJECT_SOURCE_DIR}/families/deimv2/tests/cpp/test_preprocess_decode.cpp preprocess.cpp box_decode.cpp)
  target_include_directories(test_deimv2_preprocess_decode PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_compile_options(test_deimv2_preprocess_decode PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME deimv2_preprocess_decode COMMAND test_deimv2_preprocess_decode)
  set_tests_properties(deimv2_preprocess_decode PROPERTIES LABELS "cpu")
endif()
