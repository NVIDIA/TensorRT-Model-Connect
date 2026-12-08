# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(deepseek_vl_hybrid_test_image_io STATIC image_io.cpp)
target_include_directories(deepseek_vl_hybrid_test_image_io PRIVATE ${PROJECT_SOURCE_DIR})
target_include_directories(deepseek_vl_hybrid_test_image_io SYSTEM PRIVATE ${PROJECT_SOURCE_DIR}/third_party/stb)

add_executable(test_deepseek_vl_hybrid_sdk_c sdk_consumer.c)
target_include_directories(test_deepseek_vl_hybrid_sdk_c PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/api/include)
target_link_libraries(test_deepseek_vl_hybrid_sdk_c PRIVATE trtmc_c deepseek_vl_hybrid_test_image_io)
add_executable(test_deepseek_vl_hybrid_sdk_cpp sdk_consumer.cpp)
target_include_directories(test_deepseek_vl_hybrid_sdk_cpp PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/api/include)
target_link_libraries(test_deepseek_vl_hybrid_sdk_cpp PRIVATE trtmc_c deepseek_vl_hybrid_test_image_io nlohmann_json::nlohmann_json)
add_dependencies(trtmc_model_deepseek_vl_hybrid test_deepseek_vl_hybrid_sdk_c test_deepseek_vl_hybrid_sdk_cpp)

add_executable(test_deepseek_vl_hybrid_preprocessing
  test_preprocessing.cpp ../../runtime/image.cpp)
target_include_directories(test_deepseek_vl_hybrid_preprocessing PRIVATE
  ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include ${PROJECT_SOURCE_DIR}/core/api/include)
target_link_libraries(test_deepseek_vl_hybrid_preprocessing PRIVATE nlohmann_json::nlohmann_json)
# The premerge family job builds selected CTest targets against installed plugins.
# The Python E2E also invokes these standalone SDK consumers.
add_dependencies(test_deepseek_vl_hybrid_preprocessing test_deepseek_vl_hybrid_sdk_c test_deepseek_vl_hybrid_sdk_cpp)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(test_deepseek_vl_hybrid_preprocessing PRIVATE -ffp-contract=fast)
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
    target_compile_options(test_deepseek_vl_hybrid_preprocessing PRIVATE -mfma)
  endif()
endif()
add_test(NAME test_deepseek_vl_hybrid_preprocessing COMMAND test_deepseek_vl_hybrid_preprocessing)
set_tests_properties(test_deepseek_vl_hybrid_preprocessing PROPERTIES LABELS "cpu")

set_target_properties(test_deepseek_vl_hybrid_sdk_c test_deepseek_vl_hybrid_sdk_cpp test_deepseek_vl_hybrid_preprocessing
  PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}" BUILD_RPATH "\$ORIGIN")

add_executable(test_deepseek_vl_hybrid_tokenizer_probe tokenizer_probe.cpp ../../runtime/tokenizer.cpp)
target_include_directories(test_deepseek_vl_hybrid_tokenizer_probe PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(test_deepseek_vl_hybrid_tokenizer_probe PRIVATE nlohmann_json::nlohmann_json ICU::uc ICU::i18n)
add_dependencies(test_deepseek_vl_hybrid_preprocessing test_deepseek_vl_hybrid_tokenizer_probe)
add_dependencies(trtmc_model_deepseek_vl_hybrid test_deepseek_vl_hybrid_tokenizer_probe)
set_target_properties(test_deepseek_vl_hybrid_tokenizer_probe PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

add_executable(test_deepseek_vl_hybrid_image_probe image_probe.cpp ../../runtime/image.cpp)
target_include_directories(test_deepseek_vl_hybrid_image_probe PRIVATE
  ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include ${PROJECT_SOURCE_DIR}/core/api/include)
target_link_libraries(test_deepseek_vl_hybrid_image_probe PRIVATE deepseek_vl_hybrid_test_image_io)
add_dependencies(test_deepseek_vl_hybrid_preprocessing test_deepseek_vl_hybrid_image_probe)
add_dependencies(trtmc_model_deepseek_vl_hybrid test_deepseek_vl_hybrid_image_probe)
set_target_properties(test_deepseek_vl_hybrid_image_probe PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
