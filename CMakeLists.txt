cmake_minimum_required(VERSION 3.16)
project(gene_gym VERSION 0.2.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

string(COMPARE EQUAL "${CMAKE_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}" GENE_GYM_IS_TOP_LEVEL)

add_library(gene_gym INTERFACE)
add_library(gene_gym::gene_gym ALIAS gene_gym)

target_include_directories(gene_gym INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)

if(MSVC)
    target_compile_options(gene_gym INTERFACE /W4)
else()
    target_compile_options(gene_gym INTERFACE -Wall -Wextra -Wpedantic)
endif()

option(GENE_GYM_BUILD_EXAMPLES "Build benchmark/example executables" ${GENE_GYM_IS_TOP_LEVEL})
option(GENE_GYM_BUILD_TESTS "Build unit tests" ${GENE_GYM_IS_TOP_LEVEL})
option(GENE_GYM_INSTALL "Generate CMake install targets" ${GENE_GYM_IS_TOP_LEVEL})

if(GENE_GYM_BUILD_EXAMPLES)
    add_executable(tsp_benchmark examples/tsp_benchmark.cpp)
    target_link_libraries(tsp_benchmark PRIVATE gene_gym::gene_gym)

    add_executable(min_ball_benchmark examples/min_ball_benchmark.cpp)
    target_link_libraries(min_ball_benchmark PRIVATE gene_gym::gene_gym)

    add_executable(max_cut_benchmark examples/max_cut_benchmark.cpp)
    target_link_libraries(max_cut_benchmark PRIVATE gene_gym::gene_gym)

    add_executable(knapsack_sa examples/knapsack_sa.cpp)
    target_link_libraries(knapsack_sa PRIVATE gene_gym::gene_gym)

    add_executable(scheduling_ga_woa examples/scheduling_ga_woa.cpp)
    target_link_libraries(scheduling_ga_woa PRIVATE gene_gym::gene_gym)

    add_executable(grid_routing_benchmark examples/grid_routing_benchmark.cpp)
    target_link_libraries(grid_routing_benchmark PRIVATE gene_gym::gene_gym)

    add_executable(continuous_benchmark examples/continuous_benchmark.cpp)
    target_link_libraries(continuous_benchmark PRIVATE gene_gym::gene_gym)

    add_executable(mo_benchmark examples/mo_benchmark.cpp)
    target_link_libraries(mo_benchmark PRIVATE gene_gym::gene_gym)
endif()

if(GENE_GYM_BUILD_TESTS)
    enable_testing()
    foreach(test_name IN ITEMS
        test_utilities
        test_continuous_solvers
        test_combinatorial_solvers
        test_multiobjective_and_search
        test_umbrella_and_validation
        test_playground_api
    )
        add_executable(${test_name} "tests/${test_name}.cpp")
        target_link_libraries(${test_name} PRIVATE gene_gym::gene_gym)
        if(test_name STREQUAL "test_playground_api")
            target_include_directories(${test_name} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/web")
        endif()
        add_test(NAME ${test_name} COMMAND ${test_name})
    endforeach()

    # Verify every public header compiles standalone (twice for include-guard safety)
    # and links together cleanly across independent translation units (ODR check).
    file(GLOB_RECURSE GENE_GYM_PUBLIC_HEADERS CONFIGURE_DEPENDS
        RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/gene_gym/*.hpp"
    )
    list(SORT GENE_GYM_PUBLIC_HEADERS)

    set(GENE_GYM_HEADER_CHECK_SOURCES
        "${CMAKE_CURRENT_BINARY_DIR}/header_checks/main.cpp"
    )
    file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/header_checks/main.cpp" "int main() { return 0; }\n")

    foreach(hdr IN LISTS GENE_GYM_PUBLIC_HEADERS)
        string(REGEX REPLACE "[^A-Za-z0-9_]" "_" hdr_id "${hdr}")
        set(chk_file "${CMAKE_CURRENT_BINARY_DIR}/header_checks/check_${hdr_id}.cpp")
        file(WRITE "${chk_file}" "#include \"${hdr}\"\n#include \"${hdr}\"\n")
        list(APPEND GENE_GYM_HEADER_CHECK_SOURCES "${chk_file}")
    endforeach()

    add_executable(gene_gym_header_checks ${GENE_GYM_HEADER_CHECK_SOURCES})
    target_link_libraries(gene_gym_header_checks PRIVATE gene_gym::gene_gym)
    add_test(NAME gene_gym_header_checks COMMAND gene_gym_header_checks)
endif()

if(GENE_GYM_INSTALL)
    install(TARGETS gene_gym EXPORT gene_gymTargets)
    install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
    install(EXPORT gene_gymTargets
        FILE gene_gymTargets.cmake
        NAMESPACE gene_gym::
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/gene_gym
    )

    configure_package_config_file(
        ${CMAKE_CURRENT_SOURCE_DIR}/cmake/gene_gymConfig.cmake.in
        ${CMAKE_CURRENT_BINARY_DIR}/gene_gymConfig.cmake
        INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/gene_gym
    )
    write_basic_package_version_file(
        ${CMAKE_CURRENT_BINARY_DIR}/gene_gymConfigVersion.cmake
        VERSION ${PROJECT_VERSION}
        COMPATIBILITY SameMajorVersion
    )
    install(FILES
        ${CMAKE_CURRENT_BINARY_DIR}/gene_gymConfig.cmake
        ${CMAKE_CURRENT_BINARY_DIR}/gene_gymConfigVersion.cmake
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/gene_gym
    )
endif()
