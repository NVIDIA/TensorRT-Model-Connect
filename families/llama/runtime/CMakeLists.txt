# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_llama SHARED
  bpe_tokenizer.cpp
  chat_templates.cpp
  kv_cache.cpp
  pipeline.cpp
  plugin.cpp
  plugin_helpers.cpp
  sampler.cpp
  speculative/engine.cpp
  speculative/eagle3.cpp
  speculative/pipeline.cpp
)

target_include_directories(trtmc_model_llama
  PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_llama SYSTEM PRIVATE
  ${TRTMC_CUDA_INCLUDE_DIR}
)
target_link_libraries(trtmc_model_llama PRIVATE
  trtmc_core
  nlohmann_json::nlohmann_json
  ${TRTMC_CUDART_LIBRARY}
)
target_compile_options(trtmc_model_llama PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>"
  "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>"
)
set_target_properties(trtmc_model_llama PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_llama
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)

if(TRTMC_BUILD_TESTS)
  add_executable(test_llama_sdk ../tests/cpp/sdk_consumer.cpp ../tests/cpp/sdk_consumer.c)
  target_link_libraries(test_llama_sdk PRIVATE trtmc_c nlohmann_json::nlohmann_json)
  target_compile_options(test_llama_sdk PRIVATE -Wall -Wextra -Wpedantic -Werror)
  set_target_properties(test_llama_sdk PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

  add_executable(test_llama_task_contract ../tests/cpp/test_llama_task_contract.cpp ../tests/cpp/task_host_cuda.cpp)
  target_include_directories(test_llama_task_contract PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_include_directories(test_llama_task_contract SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
  target_link_libraries(test_llama_task_contract PRIVATE trtmc_model_llama trtmc_core)
  set_target_properties(test_llama_task_contract PROPERTIES ENABLE_EXPORTS ON)
  target_compile_options(test_llama_task_contract PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME llama_task_contract COMMAND test_llama_task_contract)
  set_tests_properties(llama_task_contract PROPERTIES LABELS cpu)
  add_dependencies(test_llama_task_contract test_llama_sdk)

  add_executable(llama_speculative_validation
    ${PROJECT_SOURCE_DIR}/families/llama/tests/cpp/speculative_validation.cpp)
  add_executable(llama_speculative_benchmark
    ${PROJECT_SOURCE_DIR}/families/llama/tests/cpp/speculative_benchmark.cpp)
  add_executable(test_llama_speculative_contract
    ${PROJECT_SOURCE_DIR}/families/llama/tests/cpp/test_speculative_contract.cpp)
  foreach(spec_target IN ITEMS llama_speculative_validation llama_speculative_benchmark test_llama_speculative_contract)
    target_include_directories(${spec_target} PRIVATE ${PROJECT_SOURCE_DIR})
    target_link_libraries(${spec_target} PRIVATE trtmc_model_llama trtmc_backend_trt
      trtmc_core nlohmann_json::nlohmann_json ${TRTMC_CUDART_LIBRARY})
  endforeach()
  add_test(NAME test_llama_speculative_contract COMMAND test_llama_speculative_contract)
  foreach(test_name IN ITEMS test_llama_chat_template test_llama_native_kv_cache
                             test_llama_pretokenizer_variant test_llama_tokenizer_special_tokens)
    add_executable(${test_name}
      ${PROJECT_SOURCE_DIR}/families/llama/tests/cpp/${test_name}.cpp
    )
    target_include_directories(${test_name} PRIVATE
      ${PROJECT_SOURCE_DIR}
      ${PROJECT_SOURCE_DIR}/core/runtime/include
    )
    target_link_libraries(${test_name} PRIVATE
      trtmc_model_llama
      trtmc_core
      ${TRTMC_CUDART_LIBRARY}
    )
    add_test(NAME ${test_name} COMMAND ${test_name})
  endforeach()
  target_link_libraries(test_llama_tokenizer_special_tokens PRIVATE nlohmann_json::nlohmann_json)
  set_tests_properties(test_llama_native_kv_cache PROPERTIES SKIP_RETURN_CODE 77)

  add_executable(test_llama_plugin_helpers
    ${PROJECT_SOURCE_DIR}/families/llama/tests/cpp/test_llama_plugin_helpers.cpp
  )
  target_include_directories(test_llama_plugin_helpers PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_link_libraries(test_llama_plugin_helpers PRIVATE
    trtmc_model_llama
    trtmc_core
    nlohmann_json::nlohmann_json
  )
  target_compile_options(test_llama_plugin_helpers PRIVATE
    -Wall -Wextra -Wpedantic
  )
  add_test(NAME test_llama_plugin_helpers COMMAND test_llama_plugin_helpers)

  add_executable(test_llama_pipeline
    ${PROJECT_SOURCE_DIR}/families/llama/tests/cpp/test_llama_pipeline.cpp
  )
  target_include_directories(test_llama_pipeline PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_include_directories(test_llama_pipeline SYSTEM PRIVATE
    ${TRTMC_TRT_INCLUDE_DIR}
    ${TRTMC_CUDA_INCLUDE_DIR}
  )
  target_link_libraries(test_llama_pipeline PRIVATE
    trtmc_model_llama
    trtmc_backend_trt
    trtmc_core
    ${TRTMC_TRT_LIBRARY}
    ${TRTMC_CUDART_LIBRARY}
  )
  target_compile_options(test_llama_pipeline PRIVATE
    -Wall -Wextra -Wpedantic
  )
  add_test(NAME test_llama_pipeline COMMAND test_llama_pipeline)
  set_tests_properties(test_llama_pipeline PROPERTIES
    LABELS gpu
    SKIP_RETURN_CODE 77
  )
endif()

include(edge_llm/Adapter.cmake)

if(TRTMC_BUILD_TESTS)
  if(TRTMC_ENABLE_EDGELLM)
    add_executable(test_llama_edge_task_request ../tests/cpp/test_llama_edge_task_request.cpp)
    target_include_directories(test_llama_edge_task_request PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
    target_include_directories(test_llama_edge_task_request SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR} $<TARGET_PROPERTY:${_llama_sdk}::Core,INTERFACE_INCLUDE_DIRECTORIES>)
    if(TARGET TensorRTEdgeLLM::Core)
      target_compile_definitions(test_llama_edge_task_request PRIVATE TRTMC_LLAMA_EDGE_012=1)
    endif()
    target_link_libraries(test_llama_edge_task_request PRIVATE trtmc_model_llama trtmc_core nlohmann_json::nlohmann_json)
    add_test(NAME llama_edge_task_request COMMAND test_llama_edge_task_request)
    set_tests_properties(llama_edge_task_request PROPERTIES LABELS cpu)
  endif()
  # CPU-backed KV-cache test: CUDA calls are served from host memory, and an
  # overlapping copy fails the test.
  add_executable(test_llama_kv_cache
    ${PROJECT_SOURCE_DIR}/families/llama/tests/cpp/test_kv_cache.cpp
    kv_cache.cpp
    ${PROJECT_SOURCE_DIR}/core/runtime/primitives/device_tensor.cpp
  )
  target_include_directories(test_llama_kv_cache PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_include_directories(test_llama_kv_cache SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
  target_link_libraries(test_llama_kv_cache PRIVATE nlohmann_json::nlohmann_json)
  target_compile_options(test_llama_kv_cache PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME llama_kv_cache COMMAND test_llama_kv_cache)
endif()
