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
else()
  target_compile_definitions(trtmc_model_joy_echo PRIVATE TRTMC_JOY_ECHO_HAS_BYOK=0)
endif()
install(TARGETS trtmc_model_joy_echo LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
if(TRTMC_BUILD_TESTS)
  add_executable(test_joy_echo_sdk_cpp ${PROJECT_SOURCE_DIR}/families/joy_echo/tests/sdk_consumer.cpp)
  target_link_libraries(test_joy_echo_sdk_cpp PRIVATE trtmc_c nlohmann_json::nlohmann_json)
  target_compile_options(test_joy_echo_sdk_cpp PRIVATE -Wall -Wextra -Wpedantic -Werror)
  set_target_properties(test_joy_echo_sdk_cpp PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_executable(test_joy_echo_tokenizer ${PROJECT_SOURCE_DIR}/families/joy_echo/tests/cpp/test_tokenizer.cpp bpe_tokenizer.cpp)
  target_include_directories(test_joy_echo_tokenizer PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_joy_echo_tokenizer PRIVATE nlohmann_json::nlohmann_json)
  target_compile_options(test_joy_echo_tokenizer PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_dependencies(test_joy_echo_sdk_cpp test_joy_echo_tokenizer)
  add_executable(test_joy_echo_sampling ${PROJECT_SOURCE_DIR}/families/joy_echo/tests/cpp/test_sampling.cpp)
  target_include_directories(test_joy_echo_sampling PRIVATE ${PROJECT_SOURCE_DIR})
  target_compile_options(test_joy_echo_sampling PRIVATE -Wall -Wextra -Wpedantic -Werror -ffp-contract=off)
  add_test(NAME joy_echo_sampling COMMAND test_joy_echo_sampling)
  set_tests_properties(joy_echo_sampling PROPERTIES LABELS "cpu")
endif()
