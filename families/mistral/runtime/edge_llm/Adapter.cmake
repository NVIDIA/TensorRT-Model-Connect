# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Complete-network offload is family-owned and absent from native-only builds.
# Only the 0.12 SDK exposes the C++ API used by this owner.
if(NOT TARGET TensorRTEdgeLLM::Core)
  return()
endif()
if(NOT TARGET TensorRTEdgeLLM::Plugin)
  message(FATAL_ERROR "Mistral Edge adapter requires the complete SDK (Core and Plugin)")
endif()
target_sources(trtmc_model_mistral PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/adapter.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/device_link.cu"
)
target_compile_definitions(trtmc_model_mistral PRIVATE TRTMC_MISTRAL_EDGE_012=1)
if(TRTMC_EDGELLM_RELEASE STREQUAL "0.12.1")
  target_compile_definitions(trtmc_model_mistral PRIVATE TRTMC_MISTRAL_EDGE_PATCH_1=1)
endif()
target_link_libraries(trtmc_model_mistral PRIVATE TensorRTEdgeLLM::Core)
set_target_properties(trtmc_model_mistral PROPERTIES
  CUDA_ARCHITECTURES "${EdgeLLM_CUDA_ARCHITECTURE}"
  CUDA_SEPARABLE_COMPILATION ON
  CUDA_RESOLVE_DEVICE_SYMBOLS ON
)
add_custom_command(TARGET trtmc_model_mistral POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E copy_if_different
    $<TARGET_FILE:TensorRTEdgeLLM::Plugin> $<TARGET_FILE_DIR:trtmc_model_mistral>/libNvInfer_edgellm_plugin.so
  VERBATIM
)

if(TRTMC_BUILD_TESTS)
  add_executable(test_mistral_edge_task_request
    "${PROJECT_SOURCE_DIR}/families/mistral/tests/cpp/test_mistral_edge_task_request.cpp")
  target_include_directories(test_mistral_edge_task_request PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_mistral_edge_task_request PRIVATE trtmc_core TensorRTEdgeLLM::Core)
  if(TRTMC_EDGELLM_RELEASE STREQUAL "0.12.1")
    target_compile_definitions(test_mistral_edge_task_request PRIVATE TRTMC_MISTRAL_EDGE_PATCH_1=1)
  endif()
  add_test(NAME mistral_edge_task_request COMMAND test_mistral_edge_task_request)
  set_tests_properties(mistral_edge_task_request PROPERTIES LABELS cpu)
endif()
