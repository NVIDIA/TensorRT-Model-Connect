# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(ICU REQUIRED COMPONENTS uc i18n)
add_library(trtmc_model_glm4_moe SHARED
  kv_cache.cpp
  model.cpp
  plugin.cpp
  sampler.cpp
  tokenizer.cpp
)
target_include_directories(trtmc_model_glm4_moe PRIVATE
  ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_glm4_moe SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_glm4_moe PRIVATE
  trtmc_core nlohmann_json::nlohmann_json ICU::uc ICU::i18n ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_glm4_moe PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_glm4_moe PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}" BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_glm4_moe LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(FILES ${PROJECT_SOURCE_DIR}/families/glm4_moe/NOTICE
  DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/glm4_moe)

if(TRTMC_BUILD_TESTS)
  add_executable(test_glm4_moe_tokenizer
    ${PROJECT_SOURCE_DIR}/families/glm4_moe/tests/cpp/test_glm4_moe_tokenizer.cpp tokenizer.cpp)
  target_include_directories(test_glm4_moe_tokenizer PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_glm4_moe_tokenizer PRIVATE
    nlohmann_json::nlohmann_json ICU::uc ICU::i18n)
  target_compile_options(test_glm4_moe_tokenizer PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME test_glm4_moe_tokenizer COMMAND test_glm4_moe_tokenizer)

  add_executable(test_glm4_moe_sampler
    ${PROJECT_SOURCE_DIR}/families/glm4_moe/tests/cpp/test_glm4_moe_sampler.cpp sampler.cpp)
  target_include_directories(test_glm4_moe_sampler PRIVATE ${PROJECT_SOURCE_DIR})
  target_compile_options(test_glm4_moe_sampler PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME test_glm4_moe_sampler COMMAND test_glm4_moe_sampler)

  foreach(_language IN ITEMS c cpp)
    add_executable(test_glm4_moe_sdk_${_language}
      ${PROJECT_SOURCE_DIR}/families/glm4_moe/tests/sdk_consumer.${_language})
    target_link_libraries(test_glm4_moe_sdk_${_language} PRIVATE trtmc_c)
    target_compile_options(test_glm4_moe_sdk_${_language} PRIVATE -Wall -Wextra -Wpedantic -Werror)
    set_target_properties(test_glm4_moe_sdk_${_language} PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  endforeach()
endif()
