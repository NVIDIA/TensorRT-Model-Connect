# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(ICU REQUIRED COMPONENTS uc)

add_library(trtmc_model_pixtral_mlx SHARED pipeline.cpp plugin.cpp bpe_tokenizer.cpp)
target_include_directories(trtmc_model_pixtral_mlx PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_pixtral_mlx SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_pixtral_mlx PRIVATE ICU::uc trtmc_core nlohmann_json::nlohmann_json ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_pixtral_mlx PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_pixtral_mlx PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}" BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_pixtral_mlx LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
if(TRTMC_BUILD_TESTS)
  add_executable(test_pixtral_mlx_sdk_cpp ${PROJECT_SOURCE_DIR}/families/pixtral_mlx/tests/sdk_consumer.cpp)
  target_link_libraries(test_pixtral_mlx_sdk_cpp PRIVATE trtmc_c nlohmann_json::nlohmann_json)
  target_compile_options(test_pixtral_mlx_sdk_cpp PRIVATE -Wall -Wextra -Wpedantic -Werror)
  set_target_properties(test_pixtral_mlx_sdk_cpp PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_executable(test_pixtral_mlx_tokenizer ${PROJECT_SOURCE_DIR}/families/pixtral_mlx/tests/cpp/test_tokenizer.cpp bpe_tokenizer.cpp)
  target_link_libraries(test_pixtral_mlx_tokenizer PRIVATE ICU::uc nlohmann_json::nlohmann_json)
  target_include_directories(test_pixtral_mlx_tokenizer PRIVATE ${PROJECT_SOURCE_DIR})
  target_compile_options(test_pixtral_mlx_tokenizer PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME pixtral_mlx_tokenizer COMMAND test_pixtral_mlx_tokenizer)
  set_tests_properties(pixtral_mlx_tokenizer PROPERTIES LABELS "cpu")
endif()
