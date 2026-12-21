cmake_minimum_required(VERSION 3.20)
project(gacha VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

string(COMPARE EQUAL "${CMAKE_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}" GACHA_IS_TOP_LEVEL)

add_library(gacha INTERFACE)
add_library(gacha::gacha ALIAS gacha)

target_compile_features(gacha INTERFACE cxx_std_23)

target_include_directories(gacha INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)

if(MSVC)
    target_compile_options(gacha INTERFACE /Zc:__cplusplus)
endif()

add_library(gacha_warnings INTERFACE)
if(MSVC)
    target_compile_options(gacha_warnings INTERFACE /W4)
else()
    target_compile_options(gacha_warnings INTERFACE -Wall -Wextra -Wpedantic)
endif()

option(GACHA_BUILD_EXAMPLES "Build benchmark/example executables" ${GACHA_IS_TOP_LEVEL})
option(GACHA_BUILD_TESTS "Build unit tests" ${GACHA_IS_TOP_LEVEL})
option(GACHA_INSTALL "Generate CMake install targets" ${GACHA_IS_TOP_LEVEL})

if(GACHA_BUILD_EXAMPLES)
    foreach(example_name IN ITEMS
        tsp_benchmark
        min_ball_benchmark
        max_cut_benchmark
        knapsack_sa
        scheduling_ga_woa
        grid_routing_benchmark
        continuous_benchmark
        mo_benchmark
        engineering_benchmark
    )
        add_executable(${example_name} "examples/${example_name}.cpp")
        target_link_libraries(${example_name} PRIVATE gacha::gacha gacha_warnings)
    endforeach()
endif()

if(GACHA_BUILD_TESTS)
    enable_testing()
    foreach(test_name IN ITEMS
        test_utilities
        test_linalg_and_sampling
        test_continuous_solvers
        test_bayesian_optimization
        test_combinatorial_solvers
        test_multiobjective_and_search
        test_mcts
        test_umbrella_and_validation
        test_playground_api
    )
        add_executable(${test_name} "tests/${test_name}.cpp")
        target_link_libraries(${test_name} PRIVATE gacha::gacha gacha_warnings)
        if(test_name STREQUAL "test_playground_api")
            target_include_directories(${test_name} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/web")
        endif()
        add_test(NAME ${test_name} COMMAND ${test_name})
    endforeach()

    # Verify every public header compiles standalone (twice for include-guard safety)
    # and links together cleanly across independent translation units (ODR check).
    file(GLOB_RECURSE GACHA_PUBLIC_HEADERS CONFIGURE_DEPENDS
        RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/gacha/*.hpp"
    )
    list(SORT GACHA_PUBLIC_HEADERS)

    set(GACHA_HEADER_CHECK_SOURCES
        "${CMAKE_CURRENT_BINARY_DIR}/header_checks/main.cpp"
    )
    file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/header_checks/main.cpp" "int main() { return 0; }\n")

    foreach(hdr IN LISTS GACHA_PUBLIC_HEADERS)
        string(REGEX REPLACE "[^A-Za-z0-9_]" "_" hdr_id "${hdr}")
        set(chk_file "${CMAKE_CURRENT_BINARY_DIR}/header_checks/check_${hdr_id}.cpp")
        file(WRITE "${chk_file}" "#include \"${hdr}\"\n#include \"${hdr}\"\n")
        list(APPEND GACHA_HEADER_CHECK_SOURCES "${chk_file}")
    endforeach()

    add_executable(gacha_header_checks ${GACHA_HEADER_CHECK_SOURCES})
    target_link_libraries(gacha_header_checks PRIVATE gacha::gacha gacha_warnings)
    add_test(NAME gacha_header_checks COMMAND gacha_header_checks)
endif()

if(GACHA_INSTALL)
    install(TARGETS gacha EXPORT gachaTargets)
    install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
    install(EXPORT gachaTargets
        FILE gachaTargets.cmake
        NAMESPACE gacha::
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/gacha
    )

    configure_package_config_file(
        ${CMAKE_CURRENT_SOURCE_DIR}/cmake/gachaConfig.cmake.in
        ${CMAKE_CURRENT_BINARY_DIR}/gachaConfig.cmake
        INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/gacha
    )
    write_basic_package_version_file(
        ${CMAKE_CURRENT_BINARY_DIR}/gachaConfigVersion.cmake
        VERSION ${PROJECT_VERSION}
        COMPATIBILITY SameMajorVersion
    )
    install(FILES
        ${CMAKE_CURRENT_BINARY_DIR}/gachaConfig.cmake
        ${CMAKE_CURRENT_BINARY_DIR}/gachaConfigVersion.cmake
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/gacha
    )
endif()
