# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(Python3 REQUIRED COMPONENTS Interpreter)
set(prompt_tables "${CMAKE_CURRENT_BINARY_DIR}/kandinsky5_prompt_tables.h")
add_custom_command(
  OUTPUT "${prompt_tables}"
  COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/generate_prompt_tables.py"
    "${prompt_tables}"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/generate_prompt_tables.py"
  VERBATIM
)
add_library(trtmc_model_kandinsky5 SHARED pipeline.cpp plugin.cpp bpe_tokenizer.cpp "${prompt_tables}")
target_include_directories(trtmc_model_kandinsky5 PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
target_include_directories(trtmc_model_kandinsky5 PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_kandinsky5 SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_kandinsky5 PRIVATE trtmc_core nlohmann_json::nlohmann_json ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_kandinsky5 PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>")
# Match the reference's separate FP32 multiplies and adds in guidance and Euler updates.
set_source_files_properties(pipeline.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
set_target_properties(trtmc_model_kandinsky5 PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}" BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
if(TARGET trtmc_byok_tvm_ffi)
  target_sources(trtmc_model_kandinsky5 PRIVATE rotary.cu)
  target_compile_definitions(trtmc_model_kandinsky5 PRIVATE TRTMC_KANDINSKY5_HAS_BYOK=1)
  target_include_directories(trtmc_model_kandinsky5 SYSTEM PRIVATE ${TRTMC_TVM_FFI_INCLUDE_DIR})
  target_link_libraries(trtmc_model_kandinsky5 PRIVATE
    trtmc_byok_tvm_ffi ${TRTMC_TVM_FFI_LIBRARY} ${CMAKE_DL_LIBS})
  set_property(TARGET trtmc_model_kandinsky5 APPEND PROPERTY
    INSTALL_RPATH "\$ORIGIN/../../tvm_ffi/lib;${TRTMC_TVM_FFI_LIBRARY_DIR}")
endif()
install(TARGETS trtmc_model_kandinsky5 LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
if(TRTMC_BUILD_TESTS)
  add_executable(test_kandinsky5_sdk_cpp ${PROJECT_SOURCE_DIR}/families/kandinsky5/tests/sdk_consumer.cpp)
  target_link_libraries(test_kandinsky5_sdk_cpp PRIVATE trtmc_c nlohmann_json::nlohmann_json)
  target_compile_options(test_kandinsky5_sdk_cpp PRIVATE -Wall -Wextra -Wpedantic -Werror)
  set_target_properties(test_kandinsky5_sdk_cpp PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_executable(test_kandinsky5_sampling ${PROJECT_SOURCE_DIR}/families/kandinsky5/tests/cpp/test_sampling.cpp)
  target_link_libraries(test_kandinsky5_sampling PRIVATE nlohmann_json::nlohmann_json)
  target_include_directories(test_kandinsky5_sampling PRIVATE ${PROJECT_SOURCE_DIR})
  target_compile_options(test_kandinsky5_sampling PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME kandinsky5_sampling COMMAND test_kandinsky5_sampling)
  set_tests_properties(kandinsky5_sampling PROPERTIES LABELS "cpu")
  add_executable(test_kandinsky5_tokenizer ${PROJECT_SOURCE_DIR}/families/kandinsky5/tests/cpp/test_tokenizer.cpp)
  target_link_libraries(test_kandinsky5_tokenizer PRIVATE trtmc_model_kandinsky5 trtmc_core)
  target_include_directories(test_kandinsky5_tokenizer PRIVATE ${PROJECT_SOURCE_DIR})
  target_compile_options(test_kandinsky5_tokenizer PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME kandinsky5_tokenizer COMMAND test_kandinsky5_tokenizer)
  set_tests_properties(kandinsky5_tokenizer PROPERTIES LABELS "cpu")
endif()
