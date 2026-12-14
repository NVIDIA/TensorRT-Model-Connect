# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_poolformer SHARED
  image_preprocess.cpp
  pipeline.cpp
  plugin.cpp
)

target_include_directories(trtmc_model_poolformer
  PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_poolformer SYSTEM PRIVATE
  ${TRTMC_CUDA_INCLUDE_DIR}
)
target_link_libraries(trtmc_model_poolformer PRIVATE
  trtmc_core
  nlohmann_json::nlohmann_json
  ${TRTMC_CUDART_LIBRARY}
)
# Keep Pillow's coefficient rounding independent of host FMA contraction.
set_source_files_properties(image_preprocess.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
target_compile_options(trtmc_model_poolformer PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>"
)
set_target_properties(trtmc_model_poolformer PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_poolformer
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)
install(FILES ${PROJECT_SOURCE_DIR}/families/poolformer/NOTICE
  DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/poolformer
)

if(TRTMC_BUILD_TESTS)
  add_executable(test_poolformer_image_preprocess
    ${PROJECT_SOURCE_DIR}/families/poolformer/tests/cpp/test_image_preprocess.cpp
  )
  target_include_directories(test_poolformer_image_preprocess PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_link_libraries(test_poolformer_image_preprocess PRIVATE
    trtmc_model_poolformer
  )
  target_compile_options(test_poolformer_image_preprocess PRIVATE
    -Wall -Wextra -Wpedantic -Werror
  )
  set_target_properties(test_poolformer_image_preprocess PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )
  add_test(
    NAME test_poolformer_image_preprocess
    COMMAND test_poolformer_image_preprocess
  )
  set_tests_properties(test_poolformer_image_preprocess PROPERTIES LABELS "cpu")

  # Direct public C and C++ SDK callers, run by the family E2E.
  foreach(_language IN ITEMS c cpp)
    add_executable(test_poolformer_sdk_${_language}
      ${PROJECT_SOURCE_DIR}/families/poolformer/tests/sdk_consumer.${_language}
    )
    target_link_libraries(test_poolformer_sdk_${_language} PRIVATE trtmc_c)
    target_compile_options(test_poolformer_sdk_${_language} PRIVATE
      -Wall -Wextra -Wpedantic -Werror
    )
    set_target_properties(test_poolformer_sdk_${_language} PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    )
  endforeach()
  add_dependencies(test_poolformer_image_preprocess
    test_poolformer_sdk_c
    test_poolformer_sdk_cpp
  )
endif()
