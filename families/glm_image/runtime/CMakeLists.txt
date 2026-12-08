# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_glm_image SHARED
  ar_sampling.cpp
  glyph_tokenizer.cpp
  pipeline.cpp
  plugin.cpp
  runtime_config.cpp
  scheduler.cpp
  tokenizer.cpp
)

target_include_directories(trtmc_model_glm_image
  PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_glm_image SYSTEM PRIVATE
  ${TRTMC_CUDA_INCLUDE_DIR}
)
target_link_libraries(trtmc_model_glm_image PRIVATE
  trtmc_core
  nlohmann_json::nlohmann_json
  ${TRTMC_CUDART_LIBRARY}
)
target_compile_options(trtmc_model_glm_image PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>"
  "$<$<COMPILE_LANGUAGE:CUDA>:-Wall;-Wextra>"
)
set_target_properties(trtmc_model_glm_image PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_glm_image
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)
install(FILES
  ${CMAKE_CURRENT_SOURCE_DIR}/../NOTICE
  ${CMAKE_CURRENT_SOURCE_DIR}/../UNICODE_LICENSE.txt
  DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/glm_image
)

if(TRTMC_BUILD_TESTS)
  add_executable(test_glm_image_host
    ${PROJECT_SOURCE_DIR}/families/glm_image/tests/cpp/test_glm_image_host.cpp
    ar_sampling.cpp
    glyph_tokenizer.cpp
    runtime_config.cpp
    scheduler.cpp
    tokenizer.cpp
  )
  target_include_directories(test_glm_image_host PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_link_libraries(test_glm_image_host PRIVATE
    nlohmann_json::nlohmann_json
  )
  target_compile_options(test_glm_image_host PRIVATE
    -Wall -Wextra -Wpedantic -Werror
  )
  add_test(NAME glm_image_host COMMAND test_glm_image_host)
  set_tests_properties(glm_image_host PROPERTIES LABELS "cpu")

  foreach(_language IN ITEMS c cpp)
    add_executable(test_glm_image_sdk_${_language}
      ${PROJECT_SOURCE_DIR}/families/glm_image/tests/sdk_consumer.${_language}
    )
    target_link_libraries(test_glm_image_sdk_${_language} PRIVATE trtmc_c)
    target_compile_options(test_glm_image_sdk_${_language} PRIVATE
      -Wall -Wextra -Wpedantic -Werror
    )
    set_target_properties(test_glm_image_sdk_${_language} PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    )
  endforeach()
  add_dependencies(test_glm_image_host
    test_glm_image_sdk_c
    test_glm_image_sdk_cpp
  )
endif()
