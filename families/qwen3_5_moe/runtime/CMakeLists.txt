# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_qwen3_5_moe SHARED plugin.cpp
  bpe_tokenizer.cpp
  chat_templates.cpp
  gdn_kernels_init.cpp
  hybrid_state.cpp
  kv_cache.cpp
  pipeline.cpp
  plugin_helpers.cpp
  recurrent_state.cpp
  sampler.cpp
  native_media.cpp
  native_visual.cpp
  mtp_scheduler.cpp
  paired.cpp
)
target_include_directories(trtmc_model_qwen3_5_moe PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_qwen3_5_moe SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_qwen3_5_moe PRIVATE trtmc_core nlohmann_json::nlohmann_json ${TRTMC_CUDART_LIBRARY} ${CMAKE_DL_LIBS})
target_compile_options(trtmc_model_qwen3_5_moe PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>"
  "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>"
)
set_target_properties(trtmc_model_qwen3_5_moe PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}" BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
if(TARGET trtmc_byok_tvm_ffi)
  target_sources(trtmc_model_qwen3_5_moe PRIVATE
    gdn_kernels.cu
    gdn_kernels_ffi.cpp
  )
  target_include_directories(trtmc_model_qwen3_5_moe SYSTEM PRIVATE ${TRTMC_TVM_FFI_INCLUDE_DIR})
  target_link_libraries(trtmc_model_qwen3_5_moe PRIVATE ${TRTMC_TVM_FFI_LIBRARY})
  add_dependencies(trtmc_model_qwen3_5_moe trtmc_byok_tvm_ffi)
  target_compile_definitions(trtmc_model_qwen3_5_moe PRIVATE TRTMC_QWEN3_5_MOE_HAS_GDN_KERNELS=1)
  target_compile_options(trtmc_model_qwen3_5_moe PRIVATE
    "$<$<COMPILE_LANGUAGE:CUDA>:--fmad=true;--prec-div=true;--prec-sqrt=true;--ftz=false>"
  )
  set_property(TARGET trtmc_model_qwen3_5_moe APPEND PROPERTY BUILD_RPATH "${TRTMC_TVM_FFI_LIBRARY_DIR}")
  set_property(TARGET trtmc_model_qwen3_5_moe APPEND PROPERTY INSTALL_RPATH "\$ORIGIN/../../tvm_ffi/lib;${TRTMC_TVM_FFI_LIBRARY_DIR}")
else()
  target_compile_definitions(trtmc_model_qwen3_5_moe PRIVATE TRTMC_QWEN3_5_MOE_HAS_GDN_KERNELS=0)
endif()
install(TARGETS trtmc_model_qwen3_5_moe LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

include(edge_llm/Adapter.cmake)

if(TRTMC_BUILD_TESTS)
  foreach(kind contract factory)
    add_executable(test_qwen3_5_moe_edge_${kind} ${PROJECT_SOURCE_DIR}/families/qwen3_5_moe/tests/cpp/test_qwen3_5_moe_edge_${kind}.cpp)
    target_include_directories(test_qwen3_5_moe_edge_${kind} PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include ${TRTMC_CUDA_INCLUDE_DIR})
    target_link_libraries(test_qwen3_5_moe_edge_${kind} PRIVATE nlohmann_json::nlohmann_json)
    add_test(NAME test_qwen3_5_moe_edge_${kind} COMMAND test_qwen3_5_moe_edge_${kind})
  endforeach()
  target_link_libraries(test_qwen3_5_moe_edge_factory PRIVATE trtmc_model_qwen3_5_moe trtmc_core)
  if(_qwen35_moe_sdk)
    target_compile_definitions(test_qwen3_5_moe_edge_factory PRIVATE TRTMC_HAS_EDGE_LLM=1)
    add_executable(test_qwen3_5_moe_edge_request ${PROJECT_SOURCE_DIR}/families/qwen3_5_moe/tests/cpp/test_qwen3_5_moe_edge_request.cpp)
    target_sources(test_qwen3_5_moe_edge_request PRIVATE edge_llm/device_link.cu)
    set_target_properties(test_qwen3_5_moe_edge_request PROPERTIES
      CUDA_ARCHITECTURES "${EdgeLLM_CUDA_ARCHITECTURE}" CUDA_SEPARABLE_COMPILATION ON CUDA_RESOLVE_DEVICE_SYMBOLS ON)
    target_include_directories(test_qwen3_5_moe_edge_request PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
    file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/template")
    configure_file("${PROJECT_SOURCE_DIR}/families/qwen3_5_moe/tests/data/chat_template.txt"
      "${CMAKE_CURRENT_BINARY_DIR}/template/chat_template.jinja" COPYONLY)
    target_compile_definitions(test_qwen3_5_moe_edge_request PRIVATE QWEN35_MOE_EDGE_TEMPLATE="${CMAKE_CURRENT_BINARY_DIR}/template")
    # The standalone template test has a Core/ChatTemplate static-library cycle.
    target_link_libraries(test_qwen3_5_moe_edge_request PRIVATE trtmc_core
      "$<LINK_GROUP:RESCAN,${_qwen35_moe_sdk}::Core,${_qwen35_moe_chat}>")
    add_test(NAME test_qwen3_5_moe_edge_request COMMAND test_qwen3_5_moe_edge_request)
  endif()
endif()

# Explicit model-GPU proof executables, never unprovisioned default CTest cases.
if(TRTMC_BUILD_TESTS)
  add_executable(qwen3_5_moe_edge_inference ${PROJECT_SOURCE_DIR}/families/qwen3_5_moe/tests/cpp/test_qwen3_5_moe_edge_inference.cpp)
  target_link_libraries(qwen3_5_moe_edge_inference PRIVATE trtmc_runtime trtmc_core nlohmann_json::nlohmann_json)
  # The selected E2E uses this helper with an isolated installed runtime.
  add_dependencies(test_qwen3_5_moe_edge_factory qwen3_5_moe_edge_inference)
endif()
if(TRTMC_BUILD_TESTS AND _qwen35_moe_sdk)
  add_executable(qwen3_5_moe_edge_reference ${PROJECT_SOURCE_DIR}/families/qwen3_5_moe/tests/cpp/test_qwen3_5_moe_edge_reference.cpp edge_llm/device_link.cu)
  target_link_libraries(qwen3_5_moe_edge_reference PRIVATE ${_qwen35_moe_sdk}::Core)
  add_dependencies(test_qwen3_5_moe_edge_factory qwen3_5_moe_edge_reference)
  set_target_properties(qwen3_5_moe_edge_reference PROPERTIES
    CUDA_ARCHITECTURES "${EdgeLLM_CUDA_ARCHITECTURE}" CUDA_SEPARABLE_COMPILATION ON CUDA_RESOLVE_DEVICE_SYMBOLS ON)
endif()

if(TRTMC_BUILD_TESTS AND _qwen35_moe_release_define)
  foreach(target test_qwen3_5_moe_edge_contract test_qwen3_5_moe_edge_factory
                 test_qwen3_5_moe_edge_request qwen3_5_moe_edge_reference)
    target_compile_definitions(${target} PRIVATE ${_qwen35_moe_release_define})
  endforeach()
endif()

if(TRTMC_BUILD_TESTS)
  # CPU-backed KV-cache test: CUDA calls are served from host memory, and an
  # overlapping copy fails the test.
  add_executable(test_qwen3_5_moe_kv_cache
    ${PROJECT_SOURCE_DIR}/families/qwen3_5_moe/tests/cpp/test_kv_cache.cpp
    kv_cache.cpp
    ${PROJECT_SOURCE_DIR}/core/runtime/primitives/device_tensor.cpp
  )
  target_include_directories(test_qwen3_5_moe_kv_cache PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_include_directories(test_qwen3_5_moe_kv_cache SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
  target_compile_options(test_qwen3_5_moe_kv_cache PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME qwen3_5_moe_kv_cache COMMAND test_qwen3_5_moe_kv_cache)
endif()
