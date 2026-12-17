# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_olmo_hybrid SHARED
  gdn_kernels_init.cpp
  plugin.cpp
  sampler.cpp
  tokenizer.cpp
)
target_include_directories(trtmc_model_olmo_hybrid PRIVATE
  ${PROJECT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_olmo_hybrid SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_olmo_hybrid PRIVATE
  trtmc_core nlohmann_json::nlohmann_json ${TRTMC_CUDART_LIBRARY} ${CMAKE_DL_LIBS}
)
target_compile_options(trtmc_model_olmo_hybrid PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>"
  "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>"
)
set_target_properties(trtmc_model_olmo_hybrid PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
if(TARGET trtmc_byok_tvm_ffi)
  target_sources(trtmc_model_olmo_hybrid PRIVATE
    gdn_kernels.cu
    gdn_kernels_ffi.cpp
  )
  target_include_directories(trtmc_model_olmo_hybrid SYSTEM PRIVATE
    ${TRTMC_TVM_FFI_INCLUDE_DIR}
  )
  add_dependencies(trtmc_model_olmo_hybrid trtmc_byok_tvm_ffi)
  target_link_libraries(trtmc_model_olmo_hybrid PRIVATE
    ${TRTMC_TVM_FFI_LIBRARY}
  )
  target_compile_definitions(trtmc_model_olmo_hybrid PRIVATE TRTMC_OLMO_HYBRID_HAS_GDN_KERNELS=1)
  target_compile_options(trtmc_model_olmo_hybrid PRIVATE
    "$<$<COMPILE_LANGUAGE:CUDA>:--fmad=true;--prec-div=true;--prec-sqrt=true;--ftz=false>"
  )
  set_property(TARGET trtmc_model_olmo_hybrid APPEND PROPERTY
    BUILD_RPATH "${TRTMC_TVM_FFI_LIBRARY_DIR}"
  )
  set_property(TARGET trtmc_model_olmo_hybrid APPEND PROPERTY
    INSTALL_RPATH "\$ORIGIN/../../tvm_ffi/lib;${TRTMC_TVM_FFI_LIBRARY_DIR}"
  )
else()
  target_compile_definitions(trtmc_model_olmo_hybrid PRIVATE TRTMC_OLMO_HYBRID_HAS_GDN_KERNELS=0)
endif()
install(TARGETS trtmc_model_olmo_hybrid LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/../UNICODE_LICENSE.txt
  DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/olmo_hybrid
)

if(TRTMC_BUILD_TESTS)
  add_executable(test_olmo_hybrid_text_runtime
    ../tests/cpp/test_text_runtime.cpp sampler.cpp tokenizer.cpp
  )
  target_include_directories(test_olmo_hybrid_text_runtime PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_olmo_hybrid_text_runtime PRIVATE nlohmann_json::nlohmann_json)
  target_compile_options(test_olmo_hybrid_text_runtime PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME test_olmo_hybrid_text_runtime COMMAND test_olmo_hybrid_text_runtime)
endif()
