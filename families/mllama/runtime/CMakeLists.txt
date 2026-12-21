# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_mllama SHARED
  bpe_tokenizer.cpp
  image_preprocess.cpp
  plugin.cpp
  prompt.cpp
)
target_include_directories(trtmc_model_mllama PRIVATE
  ${PROJECT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_mllama SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_mllama PRIVATE
  trtmc_core
  nlohmann_json::nlohmann_json
  ${TRTMC_CUDART_LIBRARY}
)
target_compile_options(trtmc_model_mllama PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>"
)
set_target_properties(trtmc_model_mllama PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_mllama LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  # Public C++ SDK consumer the family E2E drives through the images_text_to_text Task.
  add_executable(test_mllama_sdk_cpp
    ${PROJECT_SOURCE_DIR}/families/mllama/tests/sdk_consumer.cpp
  )
  target_link_libraries(test_mllama_sdk_cpp PRIVATE trtmc_c nlohmann_json::nlohmann_json)
  target_compile_options(test_mllama_sdk_cpp PRIVATE -Wall -Wextra -Wpedantic -Werror)
  set_target_properties(test_mllama_sdk_cpp PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )

  # Run, and built, by test_e2e.py against a built bundle, so it is a target rather than a CTest case:
  # prompt rendering and tokenization of the bundle tokenizer, and the image preprocessing, against
  # the reference processor's outputs.
  add_executable(mllama_input_check
    ${PROJECT_SOURCE_DIR}/families/mllama/tests/cpp/input_check.cpp
    ${PROJECT_SOURCE_DIR}/families/mllama/runtime/bpe_tokenizer.cpp
    ${PROJECT_SOURCE_DIR}/families/mllama/runtime/image_preprocess.cpp
    ${PROJECT_SOURCE_DIR}/families/mllama/runtime/prompt.cpp
  )
  target_include_directories(mllama_input_check PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_link_libraries(mllama_input_check PRIVATE trtmc_core nlohmann_json::nlohmann_json)
  target_compile_options(mllama_input_check PRIVATE -Wall -Wextra -Wpedantic -Werror)
  set_target_properties(mllama_input_check PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )

  add_executable(test_mllama_runtime
    ${PROJECT_SOURCE_DIR}/families/mllama/tests/cpp/test_runtime.cpp
    ${PROJECT_SOURCE_DIR}/families/mllama/runtime/image_preprocess.cpp
    ${PROJECT_SOURCE_DIR}/families/mllama/runtime/prompt.cpp
  )
  target_include_directories(test_mllama_runtime PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_compile_options(test_mllama_runtime PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME mllama_runtime COMMAND test_mllama_runtime)
  set_tests_properties(mllama_runtime PROPERTIES LABELS "cpu")
endif()
