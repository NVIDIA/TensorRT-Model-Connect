# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_ovis_image SHARED pipeline.cpp plugin.cpp bpe_tokenizer.cpp)
target_include_directories(trtmc_model_ovis_image PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_ovis_image SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_ovis_image PRIVATE trtmc_core nlohmann_json::nlohmann_json ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_ovis_image PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_ovis_image PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}" BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_ovis_image LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
if(TRTMC_BUILD_TESTS)
  add_executable(test_ovis_image_sdk_cpp ${PROJECT_SOURCE_DIR}/families/ovis_image/tests/sdk_consumer.cpp)
  target_link_libraries(test_ovis_image_sdk_cpp PRIVATE trtmc_c nlohmann_json::nlohmann_json)
  target_compile_options(test_ovis_image_sdk_cpp PRIVATE -Wall -Wextra -Wpedantic -Werror)
  set_target_properties(test_ovis_image_sdk_cpp PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_executable(test_ovis_image_sampling ${PROJECT_SOURCE_DIR}/families/ovis_image/tests/cpp/test_sampling.cpp)
  target_link_libraries(test_ovis_image_sampling PRIVATE nlohmann_json::nlohmann_json)
  target_include_directories(test_ovis_image_sampling PRIVATE ${PROJECT_SOURCE_DIR})
  target_compile_options(test_ovis_image_sampling PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME ovis_image_sampling COMMAND test_ovis_image_sampling)
  set_tests_properties(ovis_image_sampling PROPERTIES LABELS "cpu")
endif()
