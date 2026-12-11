# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_depth_anything SHARED
  image_preprocess_seam.cpp
  pipeline.cpp
  plugin.cpp
)

target_include_directories(trtmc_model_depth_anything
  PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_depth_anything SYSTEM PRIVATE
  ${TRTMC_CUDA_INCLUDE_DIR}
)
target_link_libraries(trtmc_model_depth_anything PRIVATE
  trtmc_core
  nlohmann_json::nlohmann_json
  ${TRTMC_CUDART_LIBRARY}
)
target_compile_options(trtmc_model_depth_anything PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>"
  "$<$<COMPILE_LANGUAGE:CUDA>:-Wall;-Wextra>"
)
set_target_properties(trtmc_model_depth_anything PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_depth_anything
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)

if(TRTMC_BUILD_TESTS)
  set(_depth_tests "${PROJECT_SOURCE_DIR}/families/depth_anything/tests/cpp")
  add_library(trtmc_backend_depth_fixture SHARED ${_depth_tests}/sdk_backend.cpp)
  target_include_directories(trtmc_backend_depth_fixture PRIVATE ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_link_libraries(trtmc_backend_depth_fixture PRIVATE CUDA::cudart)
  set_target_properties(trtmc_backend_depth_fixture PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

  set(_depth_fixture "${CMAKE_CURRENT_BINARY_DIR}/sdk-fixture")
  find_package(Python3 COMPONENTS Interpreter REQUIRED)
  add_custom_command(
    OUTPUT "${_depth_fixture}/depth.bundle" "${_depth_fixture}/pixels.u8"
    COMMAND ${CMAKE_COMMAND} -E env "PYTHONPATH=${PROJECT_SOURCE_DIR}/core/builder"
            ${Python3_EXECUTABLE} ${_depth_tests}/make_sdk_fixture.py "${_depth_fixture}"
    DEPENDS ${_depth_tests}/make_sdk_fixture.py
    VERBATIM)
  add_custom_target(depth_anything_fixture_data
    DEPENDS "${_depth_fixture}/depth.bundle" "${_depth_fixture}/pixels.u8")
  add_executable(test_depth_anything_sdk_contract
    ${_depth_tests}/sdk_c.c ${_depth_tests}/sdk_consumers.cpp)
  target_link_libraries(test_depth_anything_sdk_contract PRIVATE trtmc_c)
  set_target_properties(test_depth_anything_sdk_contract PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_dependencies(test_depth_anything_sdk_contract depth_anything_fixture_data
                   trtmc_backend_depth_fixture trtmc_model_depth_anything)
  add_test(NAME depth_anything_sdk_contract
    COMMAND test_depth_anything_sdk_contract
      "${_depth_fixture}/depth.bundle" $<TARGET_FILE_DIR:trtmc_model_depth_anything>
      "${_depth_fixture}/pixels.u8" 3 2 "${_depth_fixture}/result" --check-fixture)
  set_tests_properties(depth_anything_sdk_contract PROPERTIES LABELS "cpu")

  add_executable(test_depth_anything_image_preprocess
    ${PROJECT_SOURCE_DIR}/families/depth_anything/tests/cpp/test_image_preprocess_seam.cpp
  )
  target_include_directories(test_depth_anything_image_preprocess PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_link_libraries(test_depth_anything_image_preprocess PRIVATE
    trtmc_model_depth_anything
    trtmc_core
    ${TRTMC_CUDART_LIBRARY}
  )
  target_compile_options(test_depth_anything_image_preprocess PRIVATE
    -Wall -Wextra -Wpedantic
  )
  add_test(
    NAME depth_anything_image_preprocess
    COMMAND test_depth_anything_image_preprocess
  )
endif()
