# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_granitemoe SHARED
  kv_cache.cpp
  pipeline.cpp
  plugin.cpp
  sampler.cpp
  tokenizer.cpp
)

target_include_directories(trtmc_model_granitemoe
  PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_granitemoe SYSTEM PRIVATE
  ${TRTMC_CUDA_INCLUDE_DIR}
)
target_link_libraries(trtmc_model_granitemoe PRIVATE
  trtmc_core
  nlohmann_json::nlohmann_json
  ${TRTMC_CUDART_LIBRARY}
  ${CMAKE_DL_LIBS}
)
target_compile_options(trtmc_model_granitemoe PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_granitemoe PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_granitemoe
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)
install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/../UNICODE_LICENSE.txt
  DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/granitemoe
)

if(TRTMC_BUILD_TESTS)
  add_executable(granitemoe_tokenizer_probe
    ${PROJECT_SOURCE_DIR}/families/granitemoe/tests/cpp/tokenizer_probe.cpp
    tokenizer.cpp
  )
  target_include_directories(granitemoe_tokenizer_probe PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(granitemoe_tokenizer_probe PRIVATE nlohmann_json::nlohmann_json)
  target_compile_options(granitemoe_tokenizer_probe PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(TRTMC_BUILD_TESTS)
  add_executable(test_granitemoe_native_contract
    ${PROJECT_SOURCE_DIR}/families/granitemoe/tests/cpp/test_granitemoe_native_contract.cpp
    sampler.cpp
    tokenizer.cpp
  )
  target_include_directories(test_granitemoe_native_contract PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_granitemoe_native_contract PRIVATE nlohmann_json::nlohmann_json)
  target_compile_options(test_granitemoe_native_contract PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME test_granitemoe_native_contract COMMAND test_granitemoe_native_contract)
endif()
