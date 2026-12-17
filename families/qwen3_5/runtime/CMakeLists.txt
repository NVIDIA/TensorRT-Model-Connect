# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_qwen3_5 SHARED
  bpe_tokenizer.cpp
  chat_templates.cpp
  gdn_kernels_init.cpp
  hybrid_state.cpp
  kv_cache.cpp
  pipeline.cpp
  paired.cpp
  mtp_scheduler.cpp
  native_visual.cpp
  native_media.cpp
  plugin.cpp
  plugin_helpers.cpp
  recurrent_state.cpp
  sampler.cpp
  tensor_parallel.cpp
)

target_include_directories(trtmc_model_qwen3_5
  PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_qwen3_5 SYSTEM PRIVATE
  ${TRTMC_CUDA_INCLUDE_DIR}
)
target_link_libraries(trtmc_model_qwen3_5 PRIVATE
  trtmc_core
  nlohmann_json::nlohmann_json
  ${TRTMC_CUDART_LIBRARY}
  ${CMAKE_DL_LIBS}
)
target_compile_options(trtmc_model_qwen3_5 PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>"
  "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>"
)
set_target_properties(trtmc_model_qwen3_5 PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
if(TARGET trtmc_byok_tvm_ffi)
  target_sources(trtmc_model_qwen3_5 PRIVATE
    gdn_kernels.cu
    gdn_kernels_ffi.cpp
  )
  target_include_directories(trtmc_model_qwen3_5 SYSTEM PRIVATE
    ${TRTMC_TVM_FFI_INCLUDE_DIR}
  )
  add_dependencies(trtmc_model_qwen3_5 trtmc_byok_tvm_ffi)
  target_link_libraries(trtmc_model_qwen3_5 PRIVATE
    ${TRTMC_TVM_FFI_LIBRARY}
  )
  target_compile_definitions(trtmc_model_qwen3_5 PRIVATE TRTMC_QWEN3_5_HAS_GDN_KERNELS=1)
  target_compile_options(trtmc_model_qwen3_5 PRIVATE
    "$<$<COMPILE_LANGUAGE:CUDA>:--fmad=true;--prec-div=true;--prec-sqrt=true;--ftz=false>"
  )
  set_property(TARGET trtmc_model_qwen3_5 APPEND PROPERTY
    BUILD_RPATH "${TRTMC_TVM_FFI_LIBRARY_DIR}"
  )
  set_property(TARGET trtmc_model_qwen3_5 APPEND PROPERTY
    INSTALL_RPATH "\$ORIGIN/../../tvm_ffi/lib;${TRTMC_TVM_FFI_LIBRARY_DIR}"
  )
else()
  target_compile_definitions(trtmc_model_qwen3_5 PRIVATE TRTMC_QWEN3_5_HAS_GDN_KERNELS=0)
endif()
install(TARGETS trtmc_model_qwen3_5
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)

if(TRTMC_BUILD_TESTS)
  set(test_name test_qwen3_5_recurrent_output_initializers)
  add_executable(${test_name}
    ${PROJECT_SOURCE_DIR}/families/qwen3_5/tests/cpp/${test_name}.cpp
  )
  target_include_directories(${test_name} PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_link_libraries(${test_name} PRIVATE
    trtmc_model_qwen3_5
    trtmc_core
    ${TRTMC_CUDART_LIBRARY}
  )
  add_test(NAME ${test_name} COMMAND ${test_name})
endif()

include(edge_llm/Adapter.cmake)

if(TRTMC_BUILD_TESTS)
  # CPU-backed KV-cache test: CUDA calls are served from host memory, and an
  # overlapping copy fails the test.
  add_executable(test_qwen3_5_kv_cache
    ${PROJECT_SOURCE_DIR}/families/qwen3_5/tests/cpp/test_kv_cache.cpp
    kv_cache.cpp
    ${PROJECT_SOURCE_DIR}/core/runtime/primitives/device_tensor.cpp
  )
  target_include_directories(test_qwen3_5_kv_cache PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_include_directories(test_qwen3_5_kv_cache SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
  target_compile_options(test_qwen3_5_kv_cache PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME qwen3_5_kv_cache COMMAND test_qwen3_5_kv_cache)
endif()
