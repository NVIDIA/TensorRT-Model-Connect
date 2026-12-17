# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_colpali SHARED pipeline.cpp plugin.cpp bpe_tokenizer.cpp)
target_include_directories(trtmc_model_colpali PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_colpali SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_colpali PRIVATE trtmc_core nlohmann_json::nlohmann_json ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_colpali PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_colpali PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}" BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_colpali LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
if(TRTMC_BUILD_TESTS)
  add_executable(test_colpali_sdk_cpp ${PROJECT_SOURCE_DIR}/families/colpali/tests/sdk_consumer.cpp)
  target_link_libraries(test_colpali_sdk_cpp PRIVATE trtmc_c nlohmann_json::nlohmann_json)
  target_compile_options(test_colpali_sdk_cpp PRIVATE -Wall -Wextra -Wpedantic -Werror)
  set_target_properties(test_colpali_sdk_cpp PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_executable(test_colpali_math ${PROJECT_SOURCE_DIR}/families/colpali/tests/cpp/test_math.cpp)
  target_link_libraries(test_colpali_math PRIVATE trtmc_model_colpali)
  target_include_directories(test_colpali_math SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
  target_include_directories(test_colpali_math PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_compile_options(test_colpali_math PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME colpali_math COMMAND test_colpali_math)
  set_tests_properties(colpali_math PROPERTIES LABELS "cpu")
endif()
