# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_ltx2 SHARED pipeline.cpp plugin.cpp config.cpp tokenizer.cpp)
target_include_directories(trtmc_model_ltx2 PRIVATE
  ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_ltx2 SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_ltx2 PRIVATE
  trtmc_core nlohmann_json::nlohmann_json ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_ltx2 PRIVATE -Wall -Wextra -Wpedantic)
# The reference rounds the FP32 multiply and add separately during denoising.
set_property(SOURCE pipeline.cpp APPEND PROPERTY COMPILE_OPTIONS -ffp-contract=off)
set_target_properties(trtmc_model_ltx2 PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_ltx2 LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  foreach(language IN ITEMS c cpp)
    add_executable(test_ltx2_sdk_${language} ../tests/sdk_consumer.${language})
    target_link_libraries(test_ltx2_sdk_${language} PRIVATE trtmc_c nlohmann_json::nlohmann_json)
    target_compile_options(test_ltx2_sdk_${language} PRIVATE -Wall -Wextra -Wpedantic -Werror)
    set_target_properties(test_ltx2_sdk_${language} PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  endforeach()
  add_executable(test_ltx2_contract ../tests/cpp/test_contract.cpp)
  target_include_directories(test_ltx2_contract PRIVATE ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_include_directories(test_ltx2_contract SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
  target_link_libraries(test_ltx2_contract PRIVATE trtmc_model_ltx2 nlohmann_json::nlohmann_json)
  set_target_properties(test_ltx2_contract PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME test_ltx2_contract COMMAND test_ltx2_contract)
  add_executable(test_ltx2_rng ../tests/cpp/test_rng.cpp)
  target_include_directories(test_ltx2_rng PRIVATE ${PROJECT_SOURCE_DIR})
  set_target_properties(test_ltx2_rng PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME test_ltx2_rng COMMAND test_ltx2_rng)
  add_executable(test_ltx2_tokenizer ../tests/cpp/test_tokenizer.cpp tokenizer.cpp)
  target_include_directories(test_ltx2_tokenizer PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_ltx2_tokenizer PRIVATE nlohmann_json::nlohmann_json)
  set_target_properties(test_ltx2_tokenizer PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  # The checkpoint E2E invokes the tokenizer helper alongside the SDK consumers.
  foreach(language IN ITEMS c cpp)
    add_dependencies(test_ltx2_sdk_${language} test_ltx2_tokenizer)
  endforeach()
  add_executable(test_ltx2_component_probe ../tests/component_probe.cpp)
  target_include_directories(test_ltx2_component_probe PRIVATE
    ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_include_directories(test_ltx2_component_probe SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
  target_link_libraries(test_ltx2_component_probe PRIVATE
    trtmc_core nlohmann_json::nlohmann_json ${CMAKE_DL_LIBS})
  target_compile_options(test_ltx2_component_probe PRIVATE -Wall -Wextra -Wpedantic -Werror)
  set_target_properties(test_ltx2_component_probe PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
endif()
