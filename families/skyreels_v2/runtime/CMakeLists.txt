# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_skyreels_v2 SHARED plugin.cpp prompt_cleaner.cpp tokenizer.cpp)
target_include_directories(trtmc_model_skyreels_v2 PRIVATE
  ${PROJECT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_skyreels_v2 SYSTEM PRIVATE
  ${TRTMC_CUDA_INCLUDE_DIR}
)
target_link_libraries(trtmc_model_skyreels_v2 PRIVATE trtmc_core nlohmann_json::nlohmann_json ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_skyreels_v2 PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_skyreels_v2 PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_skyreels_v2 LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  add_executable(test_skyreels_unipc ${PROJECT_SOURCE_DIR}/families/skyreels_v2/tests/cpp/test_skyreels_unipc.cpp)
  target_include_directories(test_skyreels_unipc PRIVATE ${PROJECT_SOURCE_DIR})
  target_compile_options(test_skyreels_unipc PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME test_skyreels_unipc COMMAND test_skyreels_unipc)
  add_executable(test_skyreels_tokenizer ${PROJECT_SOURCE_DIR}/families/skyreels_v2/tests/cpp/test_skyreels_tokenizer.cpp)
  target_include_directories(test_skyreels_tokenizer PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_skyreels_tokenizer PRIVATE trtmc_model_skyreels_v2 nlohmann_json::nlohmann_json)
  target_compile_options(test_skyreels_tokenizer PRIVATE -Wall -Wextra -Wpedantic)
  set_target_properties(test_skyreels_tokenizer PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME test_skyreels_tokenizer COMMAND test_skyreels_tokenizer --self-test)
endif()
