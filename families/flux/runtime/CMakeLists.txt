# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_flux SHARED
  bpe_tokenizer.cpp
  unigram_tokenizer.cpp
  diffusion_helpers.cpp
  distributed_runtime.cpp
  gpu_matmul.cpp
  pipeline.cpp
  plan_sections.cpp
  task_api.cpp
  plugin.cpp
  plugin_helpers.cpp
)

target_include_directories(trtmc_model_flux
  PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_flux SYSTEM PRIVATE
  ${TRTMC_CUDA_INCLUDE_DIR}
)
target_link_libraries(trtmc_model_flux PRIVATE
  trtmc_core
  nlohmann_json::nlohmann_json
  ${TRTMC_CUDART_LIBRARY}
  CUDA::cublas
  ${CMAKE_DL_LIBS}
)
target_compile_options(trtmc_model_flux PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>"
  "$<$<COMPILE_LANGUAGE:CUDA>:-Wall;-Wextra>"
)
set_target_properties(trtmc_model_flux PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_flux
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)

if(TRTMC_BUILD_TESTS)
  add_executable(test_flux_plan_sections ../tests/cpp/test_plan_sections.cpp)
  target_include_directories(test_flux_plan_sections PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_include_directories(test_flux_plan_sections SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
  target_link_libraries(test_flux_plan_sections PRIVATE trtmc_model_flux trtmc_core nlohmann_json::nlohmann_json)
  target_compile_options(test_flux_plan_sections PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME test_flux_plan_sections COMMAND test_flux_plan_sections)
  set_tests_properties(test_flux_plan_sections PROPERTIES LABELS cpu)
  add_executable(test_flux_semantic ../tests/cpp/test_semantic.cpp)
  target_include_directories(test_flux_semantic PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_include_directories(test_flux_semantic SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
  target_link_libraries(test_flux_semantic PRIVATE trtmc_model_flux trtmc_core)
  add_test(NAME test_flux_semantic COMMAND test_flux_semantic)
  set_tests_properties(test_flux_semantic PROPERTIES LABELS cpu)
  add_executable(test_flux_sdk_c ../tests/sdk_consumer.c)
  target_link_libraries(test_flux_sdk_c PRIVATE trtmc_c)
  set_target_properties(test_flux_sdk_c PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    C_STANDARD 11 C_STANDARD_REQUIRED ON C_EXTENSIONS OFF)

  add_executable(test_flux_sdk_cpp ../tests/sdk_consumer.cpp)
  target_link_libraries(test_flux_sdk_cpp PRIVATE trtmc_c nlohmann_json::nlohmann_json)
  set_target_properties(test_flux_sdk_cpp PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)

  foreach(test_name IN ITEMS
      test_flux_batch_utils
      test_flux_denoising_step_seam
      test_flux_generation_plan
      test_flux_host_contracts
  )
    add_executable(${test_name}
      ${PROJECT_SOURCE_DIR}/families/flux/tests/cpp/${test_name}.cpp
    )
    target_include_directories(${test_name} PRIVATE
      ${PROJECT_SOURCE_DIR}
      ${PROJECT_SOURCE_DIR}/core/runtime/include
    )
    target_link_libraries(${test_name} PRIVATE trtmc_model_flux)
    target_compile_options(${test_name} PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME ${test_name} COMMAND ${test_name})
  endforeach()

  # CPU CUDA stubs live in the test, so allocation failures can be injected
  # without a GPU. Not linked against trtmc_model_flux: that would pull in
  # the real cudart/cublas symbols the stubs below need to shadow.
  add_executable(test_flux_device_buffer_alloc
    ${PROJECT_SOURCE_DIR}/families/flux/tests/cpp/test_flux_device_buffer_alloc.cpp
  )
  target_include_directories(test_flux_device_buffer_alloc PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_include_directories(test_flux_device_buffer_alloc SYSTEM PRIVATE
    ${TRTMC_CUDA_INCLUDE_DIR}
  )
  target_compile_options(test_flux_device_buffer_alloc PRIVATE
    -Wall -Wextra -Wpedantic
  )
  add_test(NAME flux_device_buffer_alloc COMMAND test_flux_device_buffer_alloc)
endif()
