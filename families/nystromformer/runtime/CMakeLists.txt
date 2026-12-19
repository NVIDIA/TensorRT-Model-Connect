# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_nystromformer SHARED plugin.cpp tokenizer.cpp)
target_include_directories(trtmc_model_nystromformer PRIVATE
  ${PROJECT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_nystromformer SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_nystromformer PRIVATE trtmc_core nlohmann_json::nlohmann_json)
target_compile_options(trtmc_model_nystromformer PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_nystromformer PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_nystromformer LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  add_executable(test_nystromformer_tokenizer ../tests/cpp/test_tokenizer.cpp tokenizer.cpp)
  target_include_directories(test_nystromformer_tokenizer PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_nystromformer_tokenizer PRIVATE nlohmann_json::nlohmann_json)
  target_compile_options(test_nystromformer_tokenizer PRIVATE -Wall -Wextra -Wpedantic)
  set_target_properties(test_nystromformer_tokenizer PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )
  foreach(language IN ITEMS c cpp)
    add_executable(test_nystromformer_sdk_${language} ../tests/sdk_consumer.${language})
    target_link_libraries(test_nystromformer_sdk_${language} PRIVATE trtmc_c)
    target_compile_options(test_nystromformer_sdk_${language} PRIVATE -Wall -Wextra -Wpedantic)
    set_target_properties(test_nystromformer_sdk_${language} PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    )
  endforeach()
  add_dependencies(test_nystromformer_sdk_cpp test_nystromformer_tokenizer)
endif()
