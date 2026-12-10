# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_aura_flow SHARED pipeline.cpp plugin.cpp sampling.cpp tokenizer.cpp)
set_source_files_properties(pipeline.cpp sampling.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
target_include_directories(trtmc_model_aura_flow PRIVATE
  ${PROJECT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_aura_flow SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_aura_flow PRIVATE trtmc_core nlohmann_json::nlohmann_json)
target_compile_options(trtmc_model_aura_flow PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_aura_flow PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_aura_flow LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(FILES ../NOTICE DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/aura_flow)

if(TRTMC_BUILD_TESTS)
  add_executable(test_aura_flow_sampling ../tests/cpp/test_sampling.cpp sampling.cpp)
  target_include_directories(test_aura_flow_sampling PRIVATE ${PROJECT_SOURCE_DIR})
  target_compile_options(test_aura_flow_sampling PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME aura_flow_sampling COMMAND test_aura_flow_sampling)
  foreach(language IN ITEMS c cpp)
    add_executable(test_aura_flow_sdk_${language} ../tests/sdk_consumer.${language})
    target_link_libraries(test_aura_flow_sdk_${language} PRIVATE trtmc_c)
    target_compile_options(test_aura_flow_sdk_${language} PRIVATE -Wall -Wextra -Wpedantic -Werror)
    set_target_properties(test_aura_flow_sdk_${language} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
    add_dependencies(trtmc_model_aura_flow test_aura_flow_sdk_${language})
  endforeach()
endif()
