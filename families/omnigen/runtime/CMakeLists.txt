# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(ICU REQUIRED COMPONENTS uc)

add_library(trtmc_model_omnigen SHARED conditioning.cpp pipeline.cpp plugin.cpp sampling.cpp tokenizer.cpp)
set_source_files_properties(conditioning.cpp pipeline.cpp sampling.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
target_include_directories(trtmc_model_omnigen PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_omnigen SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_omnigen PRIVATE trtmc_core nlohmann_json::nlohmann_json ICU::uc)
target_compile_options(trtmc_model_omnigen PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_omnigen PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    BUILD_RPATH "\$ORIGIN"
    INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_omnigen LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(FILES ../NOTICE DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/omnigen)

if(TRTMC_BUILD_TESTS)
    add_executable(test_omnigen_sampling ../tests/cpp/test_sampling.cpp sampling.cpp)
    target_include_directories(test_omnigen_sampling PRIVATE ${PROJECT_SOURCE_DIR})
    target_compile_options(test_omnigen_sampling PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME omnigen_sampling COMMAND test_omnigen_sampling)
    add_executable(test_omnigen_conditioning ../tests/cpp/test_conditioning.cpp conditioning.cpp tokenizer.cpp)
    target_include_directories(test_omnigen_conditioning PRIVATE ${PROJECT_SOURCE_DIR})
    target_link_libraries(test_omnigen_conditioning PRIVATE nlohmann_json::nlohmann_json ICU::uc)
    target_compile_options(test_omnigen_conditioning PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME omnigen_conditioning COMMAND test_omnigen_conditioning)
endif()
