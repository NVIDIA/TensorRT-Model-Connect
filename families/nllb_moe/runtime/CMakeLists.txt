# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_nllb_moe SHARED
  pipeline.cpp
  plugin.cpp
)

target_include_directories(trtmc_model_nllb_moe
  PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_nllb_moe SYSTEM PRIVATE
  ${TRTMC_CUDA_INCLUDE_DIR}
)
target_link_libraries(trtmc_model_nllb_moe PRIVATE
  trtmc_core
  nlohmann_json::nlohmann_json
  ${TRTMC_CUDART_LIBRARY}
)
target_compile_options(trtmc_model_nllb_moe PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>"
)
set_target_properties(trtmc_model_nllb_moe PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_nllb_moe
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)

if(TRTMC_BUILD_TESTS)
  add_executable(test_nllb_moe_bundle_metadata ../tests/test_bundle_metadata.cpp)
  target_include_directories(test_nllb_moe_bundle_metadata PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_nllb_moe_bundle_metadata PRIVATE nlohmann_json::nlohmann_json)
  target_compile_options(test_nllb_moe_bundle_metadata PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME nllb_moe_bundle_metadata COMMAND test_nllb_moe_bundle_metadata)
  set_tests_properties(nllb_moe_bundle_metadata PROPERTIES LABELS cpu)
  add_executable(test_nllb_moe_sdk_cpp ../tests/sdk_consumer.cpp)
  target_link_libraries(test_nllb_moe_sdk_cpp PRIVATE trtmc_c nlohmann_json::nlohmann_json)
  target_compile_options(test_nllb_moe_sdk_cpp PRIVATE -Wall -Wextra -Wpedantic -Werror)
  set_target_properties(test_nllb_moe_sdk_cpp PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
endif()
