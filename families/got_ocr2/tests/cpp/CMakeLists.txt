# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(got_ocr2_test_image_io STATIC image_io.cpp)
target_include_directories(got_ocr2_test_image_io PRIVATE ${PROJECT_SOURCE_DIR})
target_include_directories(got_ocr2_test_image_io SYSTEM PRIVATE ${PROJECT_SOURCE_DIR}/third_party/stb)

add_executable(test_got_ocr2_sdk_c sdk_consumer.c)
target_include_directories(test_got_ocr2_sdk_c PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/api/include)
target_link_libraries(test_got_ocr2_sdk_c PRIVATE trtmc_c got_ocr2_test_image_io)
add_executable(test_got_ocr2_sdk_cpp sdk_consumer.cpp)
target_include_directories(test_got_ocr2_sdk_cpp PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/api/include)
target_link_libraries(test_got_ocr2_sdk_cpp PRIVATE trtmc_c got_ocr2_test_image_io nlohmann_json::nlohmann_json)
add_dependencies(trtmc_model_got_ocr2 test_got_ocr2_sdk_c test_got_ocr2_sdk_cpp)

add_executable(test_got_ocr2_preprocessing
  test_preprocessing.cpp ../../runtime/image.cpp ../../runtime/tokenizer.cpp)
target_include_directories(test_got_ocr2_preprocessing PRIVATE
  ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include ${PROJECT_SOURCE_DIR}/core/api/include)
target_link_libraries(test_got_ocr2_preprocessing PRIVATE nlohmann_json::nlohmann_json)
# The premerge family job builds selected CTest targets against installed plugins.
# The Python E2E also invokes these standalone SDK consumers.
add_dependencies(test_got_ocr2_preprocessing test_got_ocr2_sdk_c test_got_ocr2_sdk_cpp)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(test_got_ocr2_preprocessing PRIVATE -ffp-contract=fast)
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
    target_compile_options(test_got_ocr2_preprocessing PRIVATE -mfma)
  endif()
endif()
add_test(NAME test_got_ocr2_preprocessing COMMAND test_got_ocr2_preprocessing)
set_tests_properties(test_got_ocr2_preprocessing PROPERTIES LABELS "cpu")

set_target_properties(test_got_ocr2_sdk_c test_got_ocr2_sdk_cpp test_got_ocr2_preprocessing
  PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}" BUILD_RPATH "\$ORIGIN")
