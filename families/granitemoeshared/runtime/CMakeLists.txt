# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_granitemoeshared SHARED
  kv_cache.cpp
  pipeline.cpp
  plugin.cpp
  sampler.cpp
  tokenizer.cpp
)

target_include_directories(trtmc_model_granitemoeshared
  PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_granitemoeshared SYSTEM PRIVATE
  ${TRTMC_CUDA_INCLUDE_DIR}
)
target_link_libraries(trtmc_model_granitemoeshared PRIVATE
  trtmc_core
  nlohmann_json::nlohmann_json
  ${TRTMC_CUDART_LIBRARY}
  ${CMAKE_DL_LIBS}
)
target_compile_options(trtmc_model_granitemoeshared PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_granitemoeshared PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_granitemoeshared
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)
install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/../UNICODE_LICENSE.txt
  DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/granitemoeshared
)

if(TRTMC_BUILD_TESTS)
  add_executable(granitemoeshared_tokenizer_probe
    ${PROJECT_SOURCE_DIR}/families/granitemoeshared/tests/cpp/tokenizer_probe.cpp
    tokenizer.cpp
  )
  add_custom_target(test_granitemoeshared_tokenizer_probe DEPENDS granitemoeshared_tokenizer_probe)
  target_include_directories(granitemoeshared_tokenizer_probe PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(granitemoeshared_tokenizer_probe PRIVATE nlohmann_json::nlohmann_json)
  target_compile_options(granitemoeshared_tokenizer_probe PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(TRTMC_BUILD_TESTS)
  add_executable(test_granitemoeshared_native_contract
    ${PROJECT_SOURCE_DIR}/families/granitemoeshared/tests/cpp/test_granitemoeshared_native_contract.cpp
    sampler.cpp
    tokenizer.cpp
  )
  target_include_directories(test_granitemoeshared_native_contract PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_granitemoeshared_native_contract PRIVATE nlohmann_json::nlohmann_json)
  target_compile_options(test_granitemoeshared_native_contract PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME test_granitemoeshared_native_contract COMMAND test_granitemoeshared_native_contract)
endif()

if(TRTMC_BUILD_TESTS)
  add_executable(test_granitemoeshared_stream_recovery
    ${PROJECT_SOURCE_DIR}/families/granitemoeshared/tests/cpp/test_granitemoeshared_stream_recovery.cpp
    kv_cache.cpp
    pipeline.cpp
    sampler.cpp
    tokenizer.cpp
  )
  target_include_directories(test_granitemoeshared_stream_recovery PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_include_directories(test_granitemoeshared_stream_recovery SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
  target_link_libraries(test_granitemoeshared_stream_recovery PRIVATE
    trtmc_core nlohmann_json::nlohmann_json ${TRTMC_CUDART_LIBRARY}
  )
  target_compile_options(test_granitemoeshared_stream_recovery PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME test_granitemoeshared_stream_recovery COMMAND test_granitemoeshared_stream_recovery)
endif()
