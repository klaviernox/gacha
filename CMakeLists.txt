cmake_minimum_required(VERSION 3.16)
project(gene_gym VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(gene_gym INTERFACE)
target_include_directories(gene_gym INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

if(MSVC)
    target_compile_options(gene_gym INTERFACE /W4)
else()
    target_compile_options(gene_gym INTERFACE -Wall -Wextra -Wpedantic)
endif()

option(GENE_GYM_BUILD_EXAMPLES "Build benchmark/example executables" ON)
option(GENE_GYM_BUILD_TESTS "Build unit tests" ON)

if(GENE_GYM_BUILD_EXAMPLES)
    add_executable(tsp_benchmark examples/tsp_benchmark.cpp)
    target_link_libraries(tsp_benchmark PRIVATE gene_gym)

    add_executable(min_ball_benchmark examples/min_ball_benchmark.cpp)
    target_link_libraries(min_ball_benchmark PRIVATE gene_gym)

    add_executable(max_cut_benchmark examples/max_cut_benchmark.cpp)
    target_link_libraries(max_cut_benchmark PRIVATE gene_gym)

    add_executable(knapsack_sa examples/knapsack_sa.cpp)
    target_link_libraries(knapsack_sa PRIVATE gene_gym)

    add_executable(scheduling_ga_woa examples/scheduling_ga_woa.cpp)
    target_link_libraries(scheduling_ga_woa PRIVATE gene_gym)

    add_executable(grid_routing_benchmark examples/grid_routing_benchmark.cpp)
    target_link_libraries(grid_routing_benchmark PRIVATE gene_gym)
endif()

if(GENE_GYM_BUILD_TESTS)
    enable_testing()
    add_executable(gene_gym_tests tests/test_all.cpp)
    target_link_libraries(gene_gym_tests PRIVATE gene_gym)
    add_test(NAME gene_gym_tests COMMAND gene_gym_tests)
endif()
