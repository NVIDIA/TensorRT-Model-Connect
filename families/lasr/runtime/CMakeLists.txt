# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_lasr SHARED
  ctc.cpp
  pipeline.cpp
  plugin.cpp
)
target_include_directories(trtmc_model_lasr PRIVATE
  ${PROJECT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_lasr SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_lasr PRIVATE
  trtmc_core
  nlohmann_json::nlohmann_json
  ${TRTMC_CUDART_LIBRARY}
)
target_compile_options(trtmc_model_lasr PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>"
)
set_target_properties(trtmc_model_lasr PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_lasr
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)

if(TRTMC_BUILD_TESTS)
  add_executable(test_lasr_runtime
    ${PROJECT_SOURCE_DIR}/families/lasr/tests/cpp/test_runtime.cpp
  )
  target_include_directories(test_lasr_runtime PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_include_directories(test_lasr_runtime SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
  target_link_libraries(test_lasr_runtime PRIVATE
    trtmc_model_lasr
    trtmc_core
    ${TRTMC_CUDART_LIBRARY}
  )
  target_compile_options(test_lasr_runtime PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME lasr_runtime COMMAND test_lasr_runtime)

  add_executable(test_lasr_pipeline
    ${PROJECT_SOURCE_DIR}/families/lasr/tests/cpp/test_pipeline.cpp
  )
  target_include_directories(test_lasr_pipeline PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_include_directories(test_lasr_pipeline SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
  target_link_libraries(test_lasr_pipeline PRIVATE
    trtmc_model_lasr
    trtmc_core
    ${TRTMC_CUDART_LIBRARY}
  )
  target_compile_options(test_lasr_pipeline PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME lasr_pipeline COMMAND test_lasr_pipeline)

  foreach(_language IN ITEMS c cpp)
    add_executable(test_lasr_sdk_${_language}
      ${PROJECT_SOURCE_DIR}/families/lasr/tests/sdk_consumer.${_language}
    )
    target_link_libraries(test_lasr_sdk_${_language} PRIVATE trtmc_c)
    target_compile_options(test_lasr_sdk_${_language} PRIVATE -Wall -Wextra -Wpedantic -Werror)
    set_target_properties(test_lasr_sdk_${_language} PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    )
  endforeach()
endif()
