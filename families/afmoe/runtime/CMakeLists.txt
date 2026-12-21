# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(ICU COMPONENTS uc i18n REQUIRED)

add_library(trtmc_model_afmoe SHARED
  kv_cache.cpp
  pipeline.cpp
  plugin.cpp
  sampler.cpp
  tokenizer.cpp
)
target_include_directories(trtmc_model_afmoe PRIVATE
  ${PROJECT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_afmoe SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_afmoe PRIVATE
  trtmc_core nlohmann_json::nlohmann_json ICU::uc ICU::i18n ${TRTMC_CUDART_LIBRARY}
)
target_compile_options(trtmc_model_afmoe PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_afmoe PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_afmoe LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/../OPENMDW_LICENSE.txt ${CMAKE_CURRENT_SOURCE_DIR}/../NOTICE
  DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/afmoe
)

if(TRTMC_BUILD_TESTS)
  add_executable(test_afmoe_tokenizer
    ${PROJECT_SOURCE_DIR}/families/afmoe/tests/cpp/tokenizer_probe.cpp
    tokenizer.cpp
  )
  target_include_directories(test_afmoe_tokenizer PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_afmoe_tokenizer PRIVATE nlohmann_json::nlohmann_json ICU::uc ICU::i18n)
  target_compile_options(test_afmoe_tokenizer PRIVATE -Wall -Wextra -Wpedantic)
  set_target_properties(test_afmoe_tokenizer PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )

  add_executable(test_afmoe_sampler
    ${PROJECT_SOURCE_DIR}/families/afmoe/tests/cpp/test_afmoe_sampler.cpp
    sampler.cpp
  )
  target_include_directories(test_afmoe_sampler PRIVATE ${PROJECT_SOURCE_DIR})
  target_compile_options(test_afmoe_sampler PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME test_afmoe_sampler COMMAND test_afmoe_sampler)
endif()
