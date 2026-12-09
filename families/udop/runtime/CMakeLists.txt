# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_udop SHARED image_preprocess.cpp layout.cpp plugin.cpp request.cpp tokenizer.cpp)
target_include_directories(trtmc_model_udop PRIVATE
  ${PROJECT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_udop SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_udop PRIVATE trtmc_core nlohmann_json::nlohmann_json ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_udop PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_udop PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_udop LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(FILES ../NOTICE DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/udop)

if(TRTMC_BUILD_TESTS)
  add_executable(test_udop_layout layout.cpp ../tests/cpp/test_layout.cpp)
  target_include_directories(test_udop_layout PRIVATE ${PROJECT_SOURCE_DIR})
  target_compile_options(test_udop_layout PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME udop_layout COMMAND test_udop_layout)
  set_tests_properties(udop_layout PROPERTIES LABELS "cpu")

  add_executable(test_udop_request request.cpp tokenizer.cpp ../tests/cpp/test_request.cpp)
  target_include_directories(test_udop_request PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_link_libraries(test_udop_request PRIVATE nlohmann_json::nlohmann_json)
  target_compile_options(test_udop_request PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME udop_request COMMAND test_udop_request)
  set_tests_properties(udop_request PROPERTIES LABELS "cpu")

  add_executable(test_udop_image_preprocess image_preprocess.cpp ../tests/cpp/test_image_preprocess.cpp)
  target_include_directories(test_udop_image_preprocess PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_compile_options(test_udop_image_preprocess PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME udop_image_preprocess COMMAND test_udop_image_preprocess)
  set_tests_properties(udop_image_preprocess PROPERTIES LABELS "cpu")

  foreach(_language IN ITEMS c cpp)
    add_executable(test_udop_sdk_${_language}
      ${PROJECT_SOURCE_DIR}/families/udop/tests/sdk_consumer.${_language})
    target_link_libraries(test_udop_sdk_${_language} PRIVATE trtmc_c)
    target_compile_options(test_udop_sdk_${_language} PRIVATE -Wall -Wextra -Wpedantic -Werror)
    set_target_properties(test_udop_sdk_${_language} PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  endforeach()
  add_dependencies(test_udop_layout test_udop_sdk_c test_udop_sdk_cpp)
endif()
