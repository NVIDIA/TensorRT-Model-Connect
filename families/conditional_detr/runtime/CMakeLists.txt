# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_conditional_detr SHARED
  box_decode.cpp
  image_preprocess_seam.cpp
  pipeline.cpp
  plugin.cpp
)
set_source_files_properties(image_preprocess_seam.cpp PROPERTIES
  COMPILE_OPTIONS "-Wno-missing-field-initializers;-Wno-pedantic;-Wno-unused-function"
)

target_include_directories(trtmc_model_conditional_detr
  PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_conditional_detr SYSTEM PRIVATE
  ${TRTMC_CUDA_INCLUDE_DIR}
  ${PROJECT_SOURCE_DIR}/third_party/stb
)
target_link_libraries(trtmc_model_conditional_detr PRIVATE
  trtmc_core
  nlohmann_json::nlohmann_json
  ${TRTMC_CUDART_LIBRARY}
)
target_compile_options(trtmc_model_conditional_detr PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>"
  "$<$<COMPILE_LANGUAGE:CUDA>:-Wall;-Wextra>"
)
set_target_properties(trtmc_model_conditional_detr PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_conditional_detr
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)

install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/../NOTICE
  DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/conditional_detr
)

if(TRTMC_BUILD_TESTS)
  add_executable(test_conditional_detr_decode
    ../tests/cpp/test_decode.cpp
  )
  target_link_libraries(test_conditional_detr_decode PRIVATE
    trtmc_model_conditional_detr
    trtmc_core
  )
  target_include_directories(test_conditional_detr_decode PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_compile_options(test_conditional_detr_decode PRIVATE -Wall -Wextra -Werror)
  add_test(NAME conditional_detr_decode COMMAND test_conditional_detr_decode)
  set_tests_properties(conditional_detr_decode PROPERTIES LABELS "cpu")

  add_executable(test_conditional_detr_normalization_json ../tests/cpp/test_normalization_json.cpp)
  target_include_directories(test_conditional_detr_normalization_json PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_conditional_detr_normalization_json PRIVATE nlohmann_json::nlohmann_json)
  target_compile_options(test_conditional_detr_normalization_json PRIVATE -Wall -Wextra -Werror)
  add_test(NAME conditional_detr_normalization_json COMMAND test_conditional_detr_normalization_json)
  set_tests_properties(conditional_detr_normalization_json PROPERTIES LABELS "cpu")
  add_dependencies(test_conditional_detr_decode test_conditional_detr_normalization_json)

  foreach(_language IN ITEMS c cpp)
    add_executable(test_conditional_detr_sdk_${_language}
      ../tests/sdk_consumer.${_language}
    )
    target_link_libraries(test_conditional_detr_sdk_${_language} PRIVATE trtmc_c)
    target_compile_options(test_conditional_detr_sdk_${_language} PRIVATE
      -Wall -Wextra -Wpedantic -Werror
    )
    set_target_properties(test_conditional_detr_sdk_${_language} PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    )
    add_dependencies(test_conditional_detr_decode test_conditional_detr_sdk_${_language})
  endforeach()
endif()
