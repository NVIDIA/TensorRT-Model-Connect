# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Complete-network offload is family-owned and absent from native-only builds.
# Each installation links exactly one SDK. Remove the legacy branch after
# the default SDK changes and all family owners have migrated.
if(TARGET TensorRTEdgeLLM::Core)
  if(TRTMC_EDGELLM_RELEASE STREQUAL "0.12.1")
    target_compile_definitions(trtmc_model_nemotron_omni PRIVATE TRTMC_NEMOTRON_OMNI_EDGE_0121=1)
  elseif(NOT TRTMC_EDGELLM_RELEASE STREQUAL "0.12.0")
    return()
  endif()
  set(_nemotron_omni_sdk TensorRTEdgeLLM)
  target_compile_definitions(trtmc_model_nemotron_omni PRIVATE TRTMC_NEMOTRON_OMNI_EDGE_012=1)
elseif(TARGET EdgeLLM::Core)
  set(_nemotron_omni_sdk EdgeLLM)
else()
  return()
endif()
if(NOT TARGET ${_nemotron_omni_sdk}::Plugin)
  message(FATAL_ERROR "Nemotron Omni Edge adapter requires the complete SDK (Core and Plugin)")
endif()
target_sources(trtmc_model_nemotron_omni PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/adapter.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/device_link.cu"
)
target_compile_definitions(trtmc_model_nemotron_omni PRIVATE TRTMC_HAS_EDGE_LLM=1)
target_link_libraries(trtmc_model_nemotron_omni PRIVATE ${_nemotron_omni_sdk}::Core)
set_target_properties(trtmc_model_nemotron_omni PROPERTIES
  CUDA_ARCHITECTURES "${EdgeLLM_CUDA_ARCHITECTURE}"
  CUDA_SEPARABLE_COMPILATION ON
  CUDA_RESOLVE_DEVICE_SYMBOLS ON
)
add_custom_command(TARGET trtmc_model_nemotron_omni POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E copy_if_different
    $<TARGET_FILE:${_nemotron_omni_sdk}::Plugin> $<TARGET_FILE_DIR:trtmc_model_nemotron_omni>/libNvInfer_edgellm_plugin.so
  VERBATIM
)
