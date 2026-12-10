# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_cosmos3 SHARED
  bpe_tokenizer.cpp
  conditioning.cpp
  cosmos3_unipc_cuda.cu
  distributed_runtime.cpp
  pipeline.cpp
  plugin.cpp
  runtime_config.cpp
  torch_cuda_normal.cu
  vae_cache_storage.cpp
)

set_source_files_properties(
  cosmos3_unipc_cuda.cu
  torch_cuda_normal.cu
  PROPERTIES LANGUAGE CUDA
)

target_include_directories(trtmc_model_cosmos3
  PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_cosmos3 SYSTEM PRIVATE
  ${TRTMC_CUDA_INCLUDE_DIR}
)
target_link_libraries(trtmc_model_cosmos3 PRIVATE
  trtmc_core
  nlohmann_json::nlohmann_json
  ${TRTMC_CUDART_LIBRARY}
  ${CMAKE_DL_LIBS}
)
target_compile_options(trtmc_model_cosmos3 PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>"
  "$<$<COMPILE_LANGUAGE:CUDA>:-Wall;-Wextra>"
)
set_target_properties(trtmc_model_cosmos3 PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_cosmos3
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)

if(TRTMC_BUILD_TESTS)
  foreach(test_name IN ITEMS conditioning runtime_config vae_cache task_contract)
    add_executable(test_cosmos3_${test_name}
      ${PROJECT_SOURCE_DIR}/families/cosmos3/tests/cpp/test_cosmos3_${test_name}.cpp
    )
    target_include_directories(test_cosmos3_${test_name} PRIVATE
      ${PROJECT_SOURCE_DIR}
      ${PROJECT_SOURCE_DIR}/core/runtime/include
    )
    target_include_directories(test_cosmos3_${test_name} SYSTEM PRIVATE
      ${TRTMC_CUDA_INCLUDE_DIR}
    )
    target_link_libraries(test_cosmos3_${test_name} PRIVATE trtmc_model_cosmos3)
    target_compile_options(test_cosmos3_${test_name} PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME cosmos3_${test_name} COMMAND test_cosmos3_${test_name})
  endforeach()

  set(_cosmos_fixture "${CMAKE_CURRENT_BINARY_DIR}/model-binding.bundle")
  find_package(Python3 COMPONENTS Interpreter REQUIRED)
  add_custom_command(OUTPUT "${_cosmos_fixture}"
    COMMAND ${CMAKE_COMMAND} -E env "PYTHONPATH=${PROJECT_SOURCE_DIR}/core/builder"
            ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/../tests/cpp/make_binding_fixture.py" "${_cosmos_fixture}"
    DEPENDS ../tests/cpp/make_binding_fixture.py VERBATIM)
  add_custom_target(cosmos3_binding_fixture DEPENDS "${_cosmos_fixture}")
  add_executable(test_cosmos3_model_binding ../tests/cpp/test_cosmos3_model_binding.cpp)
  target_link_libraries(test_cosmos3_model_binding PRIVATE trtmc_model_cosmos3 trtmc_core)
  set_target_properties(test_cosmos3_model_binding PROPERTIES ENABLE_EXPORTS ON)
  add_dependencies(test_cosmos3_model_binding cosmos3_binding_fixture)
  add_test(NAME cosmos3_model_binding COMMAND test_cosmos3_model_binding "${_cosmos_fixture}")
  set_tests_properties(cosmos3_model_binding PROPERTIES LABELS cpu)

  foreach(_language IN ITEMS c cpp)
    add_executable(test_cosmos3_sdk_${_language}
      ${PROJECT_SOURCE_DIR}/families/cosmos3/tests/sdk_consumer.${_language}
    )
    target_link_libraries(test_cosmos3_sdk_${_language} PRIVATE trtmc_c)
    target_compile_options(test_cosmos3_sdk_${_language} PRIVATE
      -Wall -Wextra -Wpedantic -Werror
    )
    set_target_properties(test_cosmos3_sdk_${_language} PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    )
  endforeach()
  target_link_libraries(test_cosmos3_sdk_c PRIVATE m)
  add_dependencies(trtmc_model_cosmos3 test_cosmos3_sdk_c test_cosmos3_sdk_cpp)
  set_tests_properties(cosmos3_task_contract PROPERTIES LABELS cpu)
endif()
