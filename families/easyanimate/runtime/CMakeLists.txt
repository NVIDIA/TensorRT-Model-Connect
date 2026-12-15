# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_easyanimate SHARED pipeline.cpp plugin.cpp bpe_tokenizer.cpp)
target_include_directories(trtmc_model_easyanimate PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_easyanimate SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_easyanimate PRIVATE trtmc_core nlohmann_json::nlohmann_json ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_easyanimate PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_easyanimate PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}" BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_easyanimate LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
if(TRTMC_BUILD_TESTS)
  add_executable(test_easyanimate_sdk_cpp ${PROJECT_SOURCE_DIR}/families/easyanimate/tests/sdk_consumer.cpp)
  target_link_libraries(test_easyanimate_sdk_cpp PRIVATE trtmc_c nlohmann_json::nlohmann_json)
  target_compile_options(test_easyanimate_sdk_cpp PRIVATE -Wall -Wextra -Wpedantic -Werror)
  set_target_properties(test_easyanimate_sdk_cpp PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_executable(test_easyanimate_sampling
    ${PROJECT_SOURCE_DIR}/families/easyanimate/tests/cpp/test_sampling.cpp bpe_tokenizer.cpp)
  target_link_libraries(test_easyanimate_sampling PRIVATE nlohmann_json::nlohmann_json)
  target_include_directories(test_easyanimate_sampling PRIVATE ${PROJECT_SOURCE_DIR})
  target_compile_options(test_easyanimate_sampling PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME easyanimate_sampling COMMAND test_easyanimate_sampling)
  set_tests_properties(easyanimate_sampling PROPERTIES LABELS "cpu")
endif()
