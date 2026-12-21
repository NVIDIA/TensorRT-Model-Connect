# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_pvt SHARED pipeline.cpp plugin.cpp image_preprocess.cpp)
target_include_directories(trtmc_model_pvt PRIVATE
  ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_pvt SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_pvt PRIVATE
  trtmc_core nlohmann_json::nlohmann_json ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_pvt PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_pvt PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_pvt LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  add_executable(test_pvt_preprocess ${PROJECT_SOURCE_DIR}/families/pvt/tests/cpp/test_image_preprocess.cpp)
  target_include_directories(test_pvt_preprocess PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_pvt_preprocess PRIVATE trtmc_model_pvt)
  add_test(NAME pvt_preprocess COMMAND test_pvt_preprocess)

  # Standalone consumers use the public SDK only. The family E2E supplies the real bundle.
  foreach(language IN ITEMS c cpp)
    add_executable(test_pvt_sdk_${language}
      ${PROJECT_SOURCE_DIR}/families/pvt/tests/sdk_consumer.${language})
    target_link_libraries(test_pvt_sdk_${language} PRIVATE trtmc_c)
    target_compile_options(test_pvt_sdk_${language} PRIVATE -Wall -Wextra -Wpedantic -Werror)
    set_target_properties(test_pvt_sdk_${language} PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  endforeach()

  add_executable(pvt_e2e ${PROJECT_SOURCE_DIR}/families/pvt/tests/cpp/e2e_consumer.cpp)
  add_dependencies(pvt_e2e test_pvt_sdk_c test_pvt_sdk_cpp)
  target_include_directories(pvt_e2e PRIVATE
    ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_link_libraries(pvt_e2e PRIVATE trtmc_c trtmc_core trtmc_model_pvt nlohmann_json::nlohmann_json)
  set_target_properties(pvt_e2e PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
endif()
