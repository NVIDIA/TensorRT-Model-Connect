# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(neomme_image_preprocess_obj OBJECT
  image_preprocess.cpp
)
set_target_properties(neomme_image_preprocess_obj PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(neomme_image_preprocess_obj
  PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_compile_options(neomme_image_preprocess_obj PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic;-ffp-contract=off>"
)

add_library(trtmc_model_neomme SHARED
  $<TARGET_OBJECTS:neomme_image_preprocess_obj>
  pipeline.cpp
  plugin.cpp
  tokenizer.cpp
)

target_include_directories(trtmc_model_neomme
  PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_neomme SYSTEM PRIVATE
  ${TRTMC_CUDA_INCLUDE_DIR}
)
target_link_libraries(trtmc_model_neomme PRIVATE
  trtmc_core
  nlohmann_json::nlohmann_json
  ${TRTMC_CUDART_LIBRARY}
)
target_compile_options(trtmc_model_neomme PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>"
)
set_target_properties(trtmc_model_neomme PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_neomme
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)

install(FILES ${PROJECT_SOURCE_DIR}/families/neomme/NOTICE
  DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/neomme
)

if(TRTMC_BUILD_TESTS)
  add_executable(test_neomme_tokenizer
    ${PROJECT_SOURCE_DIR}/families/neomme/tests/cpp/test_tokenizer.cpp
  )
  target_include_directories(test_neomme_tokenizer PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_link_libraries(test_neomme_tokenizer PRIVATE
    trtmc_model_neomme
    trtmc_core
    nlohmann_json::nlohmann_json
  )
  target_compile_options(test_neomme_tokenizer PRIVATE -Wall -Wextra -Wpedantic -Werror)
  set_target_properties(test_neomme_tokenizer PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )
  add_test(NAME neomme_tokenizer COMMAND test_neomme_tokenizer)
  set_tests_properties(neomme_tokenizer PROPERTIES LABELS "cpu")

  add_executable(test_neomme_image_preprocess
    ${PROJECT_SOURCE_DIR}/families/neomme/tests/cpp/test_image_preprocess.cpp
  )
  target_include_directories(test_neomme_image_preprocess PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_link_libraries(test_neomme_image_preprocess PRIVATE
    trtmc_model_neomme
    trtmc_core
    nlohmann_json::nlohmann_json
  )
  target_compile_options(test_neomme_image_preprocess PRIVATE -Wall -Wextra -Wpedantic -Werror)
  set_target_properties(test_neomme_image_preprocess PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )
  add_test(NAME neomme_image_preprocess COMMAND test_neomme_image_preprocess)
  set_tests_properties(neomme_image_preprocess PROPERTIES LABELS "cpu")

  # Verify host image preprocessing also under FMA contraction (-ffp-contract=fast; -mfma on x86_64).
  add_executable(test_neomme_image_preprocess_fma
    ${PROJECT_SOURCE_DIR}/families/neomme/tests/cpp/test_image_preprocess.cpp
    ${PROJECT_SOURCE_DIR}/families/neomme/runtime/image_preprocess.cpp
  )
  target_include_directories(test_neomme_image_preprocess_fma PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_link_libraries(test_neomme_image_preprocess_fma PRIVATE
    trtmc_core
    nlohmann_json::nlohmann_json
  )
  target_compile_options(test_neomme_image_preprocess_fma PRIVATE
    -Wall -Wextra -Wpedantic -Werror -ffp-contract=fast
    "$<$<IN_LIST:${CMAKE_SYSTEM_PROCESSOR},x86_64;AMD64>:-mfma>"
  )
  set_target_properties(test_neomme_image_preprocess_fma PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )
  add_test(NAME neomme_image_preprocess_fma COMMAND test_neomme_image_preprocess_fma)
  set_tests_properties(neomme_image_preprocess_fma PROPERTIES LABELS "cpu")

  add_executable(test_neomme_pipeline
    ${PROJECT_SOURCE_DIR}/families/neomme/tests/cpp/test_pipeline.cpp
  )
  target_include_directories(test_neomme_pipeline PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_include_directories(test_neomme_pipeline SYSTEM PRIVATE
    ${TRTMC_CUDA_INCLUDE_DIR}
  )
  target_link_libraries(test_neomme_pipeline PRIVATE
    trtmc_model_neomme
    trtmc_core
    nlohmann_json::nlohmann_json
    ${TRTMC_CUDART_LIBRARY}
  )
  target_compile_options(test_neomme_pipeline PRIVATE -Wall -Wextra -Wpedantic -Werror)
  set_target_properties(test_neomme_pipeline PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )
  add_test(NAME neomme_pipeline COMMAND test_neomme_pipeline)
  set_tests_properties(neomme_pipeline PROPERTIES LABELS "cpu")

  add_executable(test_neomme_sdk_c
    ${PROJECT_SOURCE_DIR}/families/neomme/tests/sdk_consumer.c
  )
  target_link_libraries(test_neomme_sdk_c PRIVATE trtmc_c m)
  target_compile_options(test_neomme_sdk_c PRIVATE -Wall -Wextra -Wpedantic -Werror)
  set_target_properties(test_neomme_sdk_c PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )

  add_executable(test_neomme_sdk_cpp
    ${PROJECT_SOURCE_DIR}/families/neomme/tests/sdk_consumer.cpp
  )
  target_link_libraries(test_neomme_sdk_cpp PRIVATE trtmc_c)
  target_compile_options(test_neomme_sdk_cpp PRIVATE -Wall -Wextra -Wpedantic -Werror)
  set_target_properties(test_neomme_sdk_cpp PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )
endif()
