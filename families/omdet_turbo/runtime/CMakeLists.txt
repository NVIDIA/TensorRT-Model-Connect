# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(ICU REQUIRED COMPONENTS uc i18n)

add_library(trtmc_model_omdet_turbo SHARED
  image_preprocess.cpp
  pipeline.cpp
  plugin.cpp
  postprocess.cpp
  tokenizer.cpp
)

target_include_directories(trtmc_model_omdet_turbo
  PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_omdet_turbo SYSTEM PRIVATE
  ${TRTMC_CUDA_INCLUDE_DIR}
)
target_link_libraries(trtmc_model_omdet_turbo PRIVATE
  trtmc_core
  nlohmann_json::nlohmann_json
  ICU::uc
  ICU::i18n
  ${TRTMC_CUDART_LIBRARY}
)
target_compile_options(trtmc_model_omdet_turbo PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>"
)
set_target_properties(trtmc_model_omdet_turbo PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_omdet_turbo
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)

if(TRTMC_BUILD_TESTS)
  add_executable(test_omdet_turbo_frontend
    ${PROJECT_SOURCE_DIR}/families/omdet_turbo/tests/cpp/test_frontend.cpp
  )
  target_include_directories(test_omdet_turbo_frontend PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_link_libraries(test_omdet_turbo_frontend PRIVATE
    trtmc_model_omdet_turbo
    trtmc_core
    nlohmann_json::nlohmann_json
  )
  target_compile_options(test_omdet_turbo_frontend PRIVATE
    -Wall -Wextra -Wpedantic -Werror
  )
  set_target_properties(test_omdet_turbo_frontend PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )
  add_test(NAME omdet_turbo_frontend COMMAND test_omdet_turbo_frontend)
  set_tests_properties(omdet_turbo_frontend PROPERTIES LABELS "cpu")

  add_executable(test_omdet_turbo_sdk_c
    ${PROJECT_SOURCE_DIR}/families/omdet_turbo/tests/sdk_consumer.c
  )
  target_link_libraries(test_omdet_turbo_sdk_c PRIVATE trtmc_c)
  target_compile_options(test_omdet_turbo_sdk_c PRIVATE -Wall -Wextra -Wpedantic -Werror)
  set_target_properties(test_omdet_turbo_sdk_c PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )

  add_executable(test_omdet_turbo_sdk_cpp
    ${PROJECT_SOURCE_DIR}/families/omdet_turbo/tests/sdk_consumer.cpp
  )
  target_link_libraries(test_omdet_turbo_sdk_cpp PRIVATE trtmc_c)
  target_compile_options(test_omdet_turbo_sdk_cpp PRIVATE -Wall -Wextra -Wpedantic -Werror)
  set_target_properties(test_omdet_turbo_sdk_cpp PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )
endif()
