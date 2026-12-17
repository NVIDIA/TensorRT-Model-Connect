# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(ICU REQUIRED COMPONENTS uc)

add_library(trtmc_model_irodori_tts SHARED
  duration.cpp
  pipeline.cpp
  plugin.cpp
  text_norm.cpp
  tokenizer.cpp
)
target_include_directories(trtmc_model_irodori_tts PRIVATE
  ${PROJECT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_irodori_tts SYSTEM PRIVATE
  ${TRTMC_CUDA_INCLUDE_DIR}
)
target_link_libraries(trtmc_model_irodori_tts PRIVATE
  trtmc_core
  nlohmann_json::nlohmann_json
  ICU::uc
  ${TRTMC_CUDART_LIBRARY}
)
target_compile_options(trtmc_model_irodori_tts PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_irodori_tts PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_irodori_tts LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(FILES ${PROJECT_SOURCE_DIR}/families/irodori_tts/NOTICE
  DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/irodori_tts
)

if(TRTMC_BUILD_TESTS)
  add_executable(test_irodori_tts_sdk_cpp ../tests/sdk_consumer.cpp)
  target_link_libraries(test_irodori_tts_sdk_cpp PRIVATE trtmc_c)
  add_dependencies(trtmc_model_irodori_tts test_irodori_tts_sdk_cpp)
  target_compile_options(test_irodori_tts_sdk_cpp PRIVATE -Wall -Wextra -Wpedantic)
  set_target_properties(test_irodori_tts_sdk_cpp PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )

  add_executable(test_irodori_tts_geometry ../tests/cpp/test_geometry.cpp)
  target_include_directories(test_irodori_tts_geometry PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_irodori_tts_geometry PRIVATE nlohmann_json::nlohmann_json)
  target_compile_options(test_irodori_tts_geometry PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME test_irodori_tts_geometry COMMAND test_irodori_tts_geometry)

  add_executable(test_irodori_tts_text_norm ../tests/cpp/test_text_norm.cpp text_norm.cpp)
  target_include_directories(test_irodori_tts_text_norm PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_irodori_tts_text_norm PRIVATE ICU::uc)
  target_compile_options(test_irodori_tts_text_norm PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME test_irodori_tts_text_norm COMMAND test_irodori_tts_text_norm)

  add_executable(test_irodori_tts_tokenizer ../tests/cpp/test_tokenizer.cpp tokenizer.cpp)
  target_include_directories(test_irodori_tts_tokenizer PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_irodori_tts_tokenizer PRIVATE nlohmann_json::nlohmann_json)
  target_compile_options(test_irodori_tts_tokenizer PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME test_irodori_tts_tokenizer COMMAND test_irodori_tts_tokenizer)

  add_executable(test_irodori_tts_duration ../tests/cpp/test_duration.cpp duration.cpp)
  target_include_directories(test_irodori_tts_duration PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_irodori_tts_duration PRIVATE nlohmann_json::nlohmann_json)
  target_compile_options(test_irodori_tts_duration PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME test_irodori_tts_duration COMMAND test_irodori_tts_duration)

  add_executable(test_irodori_tts_pipeline
    ../tests/cpp/test_pipeline.cpp
    duration.cpp
    pipeline.cpp
    text_norm.cpp
    tokenizer.cpp
  )
  target_include_directories(test_irodori_tts_pipeline PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_include_directories(test_irodori_tts_pipeline SYSTEM PRIVATE
    ${TRTMC_CUDA_INCLUDE_DIR}
  )
  target_link_libraries(test_irodori_tts_pipeline PRIVATE
    trtmc_core
    nlohmann_json::nlohmann_json
    ICU::uc
    ${TRTMC_CUDART_LIBRARY}
  )
  target_compile_options(test_irodori_tts_pipeline PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME test_irodori_tts_pipeline COMMAND test_irodori_tts_pipeline)
endif()
