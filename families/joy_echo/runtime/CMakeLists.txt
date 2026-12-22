# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_joy_echo SHARED pipeline.cpp plugin.cpp bpe_tokenizer.cpp)
target_include_directories(trtmc_model_joy_echo PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_joy_echo SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_joy_echo PRIVATE trtmc_core nlohmann_json::nlohmann_json ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_joy_echo PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic;-ffp-contract=off>"
)
set_target_properties(trtmc_model_joy_echo PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}" BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
if(TARGET trtmc_byok_tvm_ffi)
  target_sources(trtmc_model_joy_echo PRIVATE rms_norm.cu)
  target_compile_definitions(trtmc_model_joy_echo PRIVATE TRTMC_JOY_ECHO_HAS_BYOK=1)
  target_include_directories(trtmc_model_joy_echo SYSTEM PRIVATE ${TRTMC_TVM_FFI_INCLUDE_DIR})
  target_link_libraries(trtmc_model_joy_echo PRIVATE
    trtmc_byok_tvm_ffi ${TRTMC_TVM_FFI_LIBRARY} ${CMAKE_DL_LIBS})
  set_property(TARGET trtmc_model_joy_echo APPEND PROPERTY
    INSTALL_RPATH "\$ORIGIN/../../tvm_ffi/lib;${TRTMC_TVM_FFI_LIBRARY_DIR}")

  if(Python3_Interpreter_FOUND)
    execute_process(
      COMMAND "${Python3_EXECUTABLE}" -c
        "import importlib.util, sys; s=importlib.util.find_spec(sys.argv[1]); print(s.submodule_search_locations[0] if s else '')"
        torch
      OUTPUT_VARIABLE _joy_torch_root OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    execute_process(
      COMMAND "${Python3_EXECUTABLE}" -c
        "import importlib.util, sys; s=importlib.util.find_spec(sys.argv[1]); print(s.submodule_search_locations[0] if s else '')"
        cutlass_library
      OUTPUT_VARIABLE _joy_cutlass_root OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    find_path(TRTMC_JOY_ECHO_TORCH_HEADERS
      NAMES ATen/native/transformers/cuda/mem_eff_attention/kernel_forward.h
      HINTS "${_joy_torch_root}/include"
    )
    find_path(TRTMC_JOY_ECHO_CUTLASS_HEADERS
      NAMES cutlass/cutlass.h HINTS "${_joy_cutlass_root}/source/include"
    )
  endif()
  if(TRTMC_JOY_ECHO_TORCH_HEADERS AND TRTMC_JOY_ECHO_CUTLASS_HEADERS)
    target_sources(trtmc_model_joy_echo PRIVATE precision.cu attention.cu)
    target_compile_definitions(trtmc_model_joy_echo PRIVATE TRTMC_JOY_ECHO_HAS_PRECISION=1)
    target_include_directories(trtmc_model_joy_echo SYSTEM PRIVATE
      ${TRTMC_JOY_ECHO_TORCH_HEADERS} ${TRTMC_JOY_ECHO_CUTLASS_HEADERS})
    target_compile_options(trtmc_model_joy_echo PRIVATE
      "$<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>")
    # Resolve cuBLAS and cuBLASLt from the same directory. A transitive
    # cuBLASLt lookup can use the toolkit even when cuBLAS uses the wheel.
    target_link_libraries(trtmc_model_joy_echo PRIVATE
      "-Wl,--no-as-needed" CUDA::cublas CUDA::cublasLt "-Wl,--as-needed")
    # Use the FP32 cuBLAS implementation used by the publisher's PyTorch
    # environment. Toolkit cuBLAS can choose different accumulation algorithms.
    execute_process(
      COMMAND "${Python3_EXECUTABLE}" -c
        "from importlib.metadata import distribution; print(distribution('nvidia-cublas').locate_file('nvidia/cu13/lib'))"
      OUTPUT_VARIABLE _joy_cublas_root OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET
    )
    if(EXISTS "${_joy_cublas_root}/libcublas.so.13")
      set_property(TARGET trtmc_model_joy_echo APPEND PROPERTY BUILD_RPATH "${_joy_cublas_root}")
    endif()
    set_property(TARGET trtmc_model_joy_echo APPEND PROPERTY
      INSTALL_RPATH "\$ORIGIN/../../nvidia/cu13/lib")
    target_link_options(trtmc_model_joy_echo PRIVATE "LINKER:--disable-new-dtags")
  elseif(TRTMC_REQUIRE_NATIVE_PLUGINS)
    message(FATAL_ERROR "Joy Echo requires the PyTorch CUDA headers and nvidia-cutlass==4.2.0.0")
  endif()
else()
  target_compile_definitions(trtmc_model_joy_echo PRIVATE TRTMC_JOY_ECHO_HAS_BYOK=0)
endif()
install(TARGETS trtmc_model_joy_echo LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/../NOTICE"
  DESTINATION "${CMAKE_INSTALL_DATADIR}/trtmc/families/joy_echo")
if(TRTMC_BUILD_TESTS)
  target_compile_definitions(trtmc_model_joy_echo PRIVATE TRTMC_JOY_ECHO_TEST_TRACE)
  add_executable(test_joy_echo_sdk_cpp ${PROJECT_SOURCE_DIR}/families/joy_echo/tests/sdk_consumer.cpp)
  target_link_libraries(test_joy_echo_sdk_cpp PRIVATE trtmc_c nlohmann_json::nlohmann_json)
  target_compile_options(test_joy_echo_sdk_cpp PRIVATE -Wall -Wextra -Wpedantic -Werror)
  set_target_properties(test_joy_echo_sdk_cpp PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_executable(test_joy_echo_tokenizer ${PROJECT_SOURCE_DIR}/families/joy_echo/tests/cpp/test_tokenizer.cpp bpe_tokenizer.cpp)
  target_include_directories(test_joy_echo_tokenizer PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_joy_echo_tokenizer PRIVATE nlohmann_json::nlohmann_json)
  target_compile_options(test_joy_echo_tokenizer PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_dependencies(test_joy_echo_sdk_cpp test_joy_echo_tokenizer trtmc_model_joy_echo trtmc_backend_trt)
  add_executable(test_joy_echo_sampling ${PROJECT_SOURCE_DIR}/families/joy_echo/tests/cpp/test_sampling.cpp)
  target_include_directories(test_joy_echo_sampling PRIVATE ${PROJECT_SOURCE_DIR})
  target_compile_options(test_joy_echo_sampling PRIVATE -Wall -Wextra -Wpedantic -Werror -ffp-contract=off)
  add_test(NAME joy_echo_sampling COMMAND test_joy_echo_sampling)
  set_tests_properties(joy_echo_sampling PROPERTIES LABELS "cpu")
endif()
