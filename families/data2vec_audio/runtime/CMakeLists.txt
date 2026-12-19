# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_data2vec_audio SHARED ctc.cpp plugin.cpp)
target_include_directories(trtmc_model_data2vec_audio PRIVATE
  ${PROJECT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_data2vec_audio SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_data2vec_audio PRIVATE
  trtmc_core nlohmann_json::nlohmann_json ${TRTMC_CUDART_LIBRARY}
)
target_compile_options(trtmc_model_data2vec_audio PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_data2vec_audio PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "$ORIGIN"
  INSTALL_RPATH "$ORIGIN"
)
install(TARGETS trtmc_model_data2vec_audio LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  add_executable(test_data2vec_audio_ctc ../tests/cpp/test_ctc.cpp)
  target_include_directories(test_data2vec_audio_ctc PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_data2vec_audio_ctc PRIVATE trtmc_model_data2vec_audio)
  target_compile_options(test_data2vec_audio_ctc PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME data2vec_audio_ctc COMMAND test_data2vec_audio_ctc)

  add_executable(test_data2vec_audio_sdk_cpp ../tests/sdk_consumer.cpp)
  target_link_libraries(test_data2vec_audio_sdk_cpp PRIVATE trtmc_c nlohmann_json::nlohmann_json)
  target_compile_options(test_data2vec_audio_sdk_cpp PRIVATE -Wall -Wextra -Wpedantic -Werror)
  set_target_properties(test_data2vec_audio_sdk_cpp PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )
endif()
