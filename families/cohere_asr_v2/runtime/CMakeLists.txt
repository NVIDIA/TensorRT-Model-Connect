# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_cohere_asr_v2 SHARED
  frontend.cpp
  pipeline.cpp
  plugin.cpp
  runtime_config.cpp
  text.cpp
)

target_include_directories(trtmc_model_cohere_asr_v2
  PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_cohere_asr_v2 SYSTEM PRIVATE
  ${TRTMC_CUDA_INCLUDE_DIR}
)
target_link_libraries(trtmc_model_cohere_asr_v2 PRIVATE
  trtmc_core
  nlohmann_json::nlohmann_json
  ${TRTMC_CUDART_LIBRARY}
)
target_compile_options(trtmc_model_cohere_asr_v2 PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>"
)
set_target_properties(trtmc_model_cohere_asr_v2 PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_cohere_asr_v2
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)
install(FILES ${PROJECT_SOURCE_DIR}/families/cohere_asr_v2/NOTICE
  DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/cohere_asr_v2
)

if(TRTMC_BUILD_TESTS)
  add_executable(test_cohere_asr_v2_runtime
    ${PROJECT_SOURCE_DIR}/families/cohere_asr_v2/tests/cpp/test_runtime.cpp
    ${PROJECT_SOURCE_DIR}/families/cohere_asr_v2/runtime/frontend.cpp
    ${PROJECT_SOURCE_DIR}/families/cohere_asr_v2/runtime/pipeline.cpp
    ${PROJECT_SOURCE_DIR}/families/cohere_asr_v2/runtime/runtime_config.cpp
    ${PROJECT_SOURCE_DIR}/families/cohere_asr_v2/runtime/text.cpp
  )
  target_include_directories(test_cohere_asr_v2_runtime PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_include_directories(test_cohere_asr_v2_runtime SYSTEM PRIVATE
    ${TRTMC_CUDA_INCLUDE_DIR}
  )
  target_link_libraries(test_cohere_asr_v2_runtime PRIVATE
    trtmc_core
    nlohmann_json::nlohmann_json
    ${TRTMC_CUDART_LIBRARY}
  )
  target_compile_options(test_cohere_asr_v2_runtime PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME cohere_asr_v2_runtime COMMAND test_cohere_asr_v2_runtime)
  set_tests_properties(cohere_asr_v2_runtime PROPERTIES LABELS "cpu")

  foreach(_language IN ITEMS c cpp)
    add_executable(test_cohere_asr_v2_sdk_${_language}
      ${PROJECT_SOURCE_DIR}/families/cohere_asr_v2/tests/sdk_consumer.${_language}
    )
    target_link_libraries(test_cohere_asr_v2_sdk_${_language} PRIVATE trtmc_c)
    target_compile_options(test_cohere_asr_v2_sdk_${_language} PRIVATE
      -Wall -Wextra -Wpedantic -Werror
    )
    set_target_properties(test_cohere_asr_v2_sdk_${_language} PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    )
  endforeach()
  add_dependencies(test_cohere_asr_v2_runtime
    test_cohere_asr_v2_sdk_c
    test_cohere_asr_v2_sdk_cpp
  )
endif()
