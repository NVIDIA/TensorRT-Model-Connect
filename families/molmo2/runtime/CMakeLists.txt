# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
find_package(ICU REQUIRED COMPONENTS uc)

add_library(trtmc_model_molmo2 SHARED bpe_tokenizer.cpp preprocess.cpp plugin.cpp)
target_include_directories(trtmc_model_molmo2 PRIVATE
  ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_molmo2 SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_molmo2 PRIVATE
  trtmc_core nlohmann_json::nlohmann_json ICU::uc ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_molmo2 PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_molmo2 PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}" BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_molmo2 LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  set(_molmo2_fixture "${CMAKE_CURRENT_BINARY_DIR}/sdk_fixture.bundle")
  add_custom_command(OUTPUT "${_molmo2_fixture}"
    COMMAND ${CMAKE_COMMAND} -E env "PYTHONPATH=${PROJECT_SOURCE_DIR}/core/builder" ${Python3_EXECUTABLE}
            "${CMAKE_CURRENT_SOURCE_DIR}/../tests/cpp/make_sdk_fixture.py" "${_molmo2_fixture}"
    DEPENDS ../tests/cpp/make_sdk_fixture.py VERBATIM)
  add_custom_target(molmo2_sdk_fixture DEPENDS "${_molmo2_fixture}")
  add_executable(test_molmo2_sdk_contract ../tests/cpp/test_task_contract.cpp)
  target_link_libraries(test_molmo2_sdk_contract PRIVATE trtmc_model_molmo2 trtmc_core nlohmann_json::nlohmann_json)
  target_include_directories(test_molmo2_sdk_contract PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  set_target_properties(test_molmo2_sdk_contract PROPERTIES ENABLE_EXPORTS ON)
  add_dependencies(test_molmo2_sdk_contract molmo2_sdk_fixture)
  add_test(NAME test_molmo2_sdk_contract COMMAND test_molmo2_sdk_contract "${_molmo2_fixture}")
  set_tests_properties(test_molmo2_sdk_contract PROPERTIES LABELS "cpu")
  add_executable(molmo2_sdk ../tests/cpp/sdk_consumer.cpp ../tests/cpp/sdk_c.c)
  target_compile_features(molmo2_sdk PRIVATE c_std_11 cxx_std_17)
  target_link_libraries(molmo2_sdk PRIVATE trtmc_c nlohmann_json::nlohmann_json)
  add_dependencies(molmo2_sdk trtmc_model_molmo2 trtmc_backend_trt)
  add_dependencies(test_molmo2_sdk_contract molmo2_sdk)
  add_executable(test_molmo2_tokenizer ../tests/cpp/tokenizer_consumer.cpp bpe_tokenizer.cpp)
  target_include_directories(test_molmo2_tokenizer PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_molmo2_tokenizer PRIVATE nlohmann_json::nlohmann_json ICU::uc)
  add_executable(molmo2_qualification ${PROJECT_SOURCE_DIR}/families/molmo2/tests/cpp/qualification.cpp)
  target_include_directories(molmo2_qualification PRIVATE ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_link_libraries(molmo2_qualification PRIVATE trtmc_runtime trtmc_core nlohmann_json::nlohmann_json)
  add_dependencies(molmo2_qualification trtmc_model_molmo2 trtmc_backend_trt)
  add_executable(test_molmo2_preprocess ${PROJECT_SOURCE_DIR}/families/molmo2/tests/cpp/test_preprocess.cpp preprocess.cpp bpe_tokenizer.cpp)
  target_include_directories(test_molmo2_preprocess PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_molmo2_preprocess PRIVATE nlohmann_json::nlohmann_json ICU::uc)
  add_dependencies(test_molmo2_preprocess molmo2_qualification test_molmo2_tokenizer)
  add_test(NAME molmo2_preprocess COMMAND test_molmo2_preprocess)
endif()
