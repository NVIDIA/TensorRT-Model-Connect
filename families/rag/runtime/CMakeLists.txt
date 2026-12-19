# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(ICU REQUIRED COMPONENTS uc)

add_library(trtmc_model_rag SHARED pipeline.cpp plugin.cpp bpe_tokenizer.cpp)
target_include_directories(trtmc_model_rag PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_rag SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_rag PRIVATE ICU::uc trtmc_core nlohmann_json::nlohmann_json ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_rag PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_rag PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}" BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_rag LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
if(TRTMC_BUILD_TESTS)
  add_executable(test_rag_sdk_cpp ${PROJECT_SOURCE_DIR}/families/rag/tests/sdk_consumer.cpp)
  target_link_libraries(test_rag_sdk_cpp PRIVATE trtmc_c nlohmann_json::nlohmann_json)
  target_compile_options(test_rag_sdk_cpp PRIVATE -Wall -Wextra -Wpedantic -Werror)
  set_target_properties(test_rag_sdk_cpp PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_executable(test_rag_math ${PROJECT_SOURCE_DIR}/families/rag/tests/cpp/test_math.cpp)
  target_link_libraries(test_rag_math PRIVATE trtmc_model_rag)
  target_include_directories(test_rag_math SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
  target_include_directories(test_rag_math PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_compile_options(test_rag_math PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME rag_math COMMAND test_rag_math)
  set_tests_properties(rag_math PROPERTIES LABELS "cpu")
endif()
