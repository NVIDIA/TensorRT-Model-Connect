# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Pillow's byte rounding depends on the order of scalar operations.
set_source_files_properties(image_layout.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")

add_library(trtmc_model_llava_next SHARED bpe_tokenizer.cpp image_layout.cpp plugin.cpp)
target_include_directories(trtmc_model_llava_next PRIVATE
  ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_llava_next SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_llava_next PRIVATE
  trtmc_core nlohmann_json::nlohmann_json ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_llava_next PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_llava_next PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_llava_next LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/../NOTICE"
  DESTINATION "${CMAKE_INSTALL_DATADIR}/trtmc/families/llava_next")

if(TRTMC_BUILD_TESTS)
  add_executable(test_llava_next_image_layout image_layout.cpp
    "${PROJECT_SOURCE_DIR}/families/llava_next/tests/cpp/test_image_layout.cpp")
  target_include_directories(test_llava_next_image_layout PRIVATE
    ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  add_test(NAME llava_next_image_layout COMMAND test_llava_next_image_layout)

  add_executable(test_llava_next_input_probe
    "${PROJECT_SOURCE_DIR}/families/llava_next/tests/cpp/input_probe.cpp"
    bpe_tokenizer.cpp image_layout.cpp)
  target_include_directories(test_llava_next_input_probe PRIVATE
    ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_link_libraries(test_llava_next_input_probe PRIVATE nlohmann_json::nlohmann_json)
  set_target_properties(test_llava_next_input_probe PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

  add_executable(test_llava_next_tokenizer bpe_tokenizer.cpp
    "${PROJECT_SOURCE_DIR}/families/llava_next/tests/cpp/test_tokenizer.cpp")
  target_include_directories(test_llava_next_tokenizer PRIVATE
    ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_link_libraries(test_llava_next_tokenizer PRIVATE nlohmann_json::nlohmann_json)
  add_test(NAME llava_next_tokenizer COMMAND test_llava_next_tokenizer)
endif()
