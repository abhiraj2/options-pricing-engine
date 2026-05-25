cmake_minimum_required(VERSION 3.20)
project(gpu_options_pricer CXX OBJCXX)
set(CMAKE_CXX_STANDARD     20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_STANDARD  20)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)

# ── Dependencies ──────────────────────────────────────────────────────────────
include(FetchContent)
FetchContent_Declare(googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG        v1.14.0
    EXCLUDE_FROM_ALL)
FetchContent_Declare(googlebenchmark
    GIT_REPOSITORY https://github.com/google/benchmark.git
    GIT_TAG        v1.8.3
    EXCLUDE_FROM_ALL)
set(BENCHMARK_ENABLE_TESTING     OFF CACHE BOOL "" FORCE)
set(BENCHMARK_ENABLE_GTEST_TESTS OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest googlebenchmark)

# ── OpenMP ────────────────────────────────────────────────────────────────────
if(APPLE AND CMAKE_CXX_COMPILER_ID MATCHES "AppleClang|Clang")
    find_program(BREW brew)
    if(BREW)
        execute_process(COMMAND ${BREW} --prefix libomp
            OUTPUT_VARIABLE _LIBOMP_PREFIX
            OUTPUT_STRIP_TRAILING_WHITESPACE
            RESULT_VARIABLE _LIBOMP_RESULT)
        if(_LIBOMP_RESULT EQUAL 0 AND EXISTS "${_LIBOMP_PREFIX}")
            set(OpenMP_CXX_FLAGS     "-Xpreprocessor -fopenmp -I${_LIBOMP_PREFIX}/include")
            set(OpenMP_CXX_LIB_NAMES "omp")
            set(OpenMP_omp_LIBRARY   "${_LIBOMP_PREFIX}/lib/libomp.dylib")
        endif()
    endif()
endif()
find_package(OpenMP)

# ── Metal offline compiler (optional — requires full Xcode, not just CLT) ────
if(APPLE)
    execute_process(COMMAND xcrun --sdk macosx --find metal
        OUTPUT_VARIABLE _XCRUN_METAL
        OUTPUT_STRIP_TRAILING_WHITESPACE
        RESULT_VARIABLE _XCRUN_METAL_RESULT
        ERROR_QUIET)
    if(_XCRUN_METAL_RESULT EQUAL 0)
        message(STATUS "Metal offline compiler: ${_XCRUN_METAL}")
        set(METAL_SRC ${CMAKE_SOURCE_DIR}/src/metal/kernels.metal)
        set(METAL_AIR ${CMAKE_BINARY_DIR}/kernels.air)
        set(METAL_LIB ${CMAKE_BINARY_DIR}/kernels.metallib)
        add_custom_command(
            OUTPUT  ${METAL_AIR}
            COMMAND xcrun -sdk macosx metal -O2 -c ${METAL_SRC} -o ${METAL_AIR}
            DEPENDS ${METAL_SRC}
            COMMENT "Compiling Metal kernel (offline)")
        add_custom_command(
            OUTPUT  ${METAL_LIB}
            COMMAND xcrun -sdk macosx metallib ${METAL_AIR} -o ${METAL_LIB}
            DEPENDS ${METAL_AIR}
            COMMENT "Linking Metal library")
        add_custom_target(metal_kernel ALL DEPENDS ${METAL_LIB})
        message(STATUS "Offline Metal kernel will be built → ${METAL_LIB}")
    else()
        message(STATUS "Metal offline compiler not found (install Xcode for offline compilation).")
        message(STATUS "Runtime compilation via Metal.framework will be used instead.")
    endif()
endif()

# ── Core library ──────────────────────────────────────────────────────────────
add_library(pricer_lib STATIC
    src/pricer/black_scholes.cpp
    src/pricer/normal_dist.cpp
    src/pricer/surface.cpp
    src/pricer/monte_carlo_cpu.cpp
)
target_include_directories(pricer_lib PUBLIC include)
if(OpenMP_CXX_FOUND)
    target_link_libraries(pricer_lib PUBLIC OpenMP::OpenMP_CXX)
    target_compile_definitions(pricer_lib PUBLIC HAVE_OPENMP)
endif()
if(APPLE)
    target_sources(pricer_lib PRIVATE src/metal/pricer_bridge.mm)
    target_link_libraries(pricer_lib PUBLIC "-framework Metal" "-framework Foundation")
    target_compile_definitions(pricer_lib PUBLIC HAVE_METAL)
endif()

# ── Main executable ───────────────────────────────────────────────────────────
add_executable(pricer src/main.cpp)
target_link_libraries(pricer PRIVATE pricer_lib)

# ── Benchmarks ────────────────────────────────────────────────────────────────
add_executable(bench_pricer bench/bench_pricer.cpp)
target_link_libraries(bench_pricer PRIVATE pricer_lib benchmark::benchmark)

# ── Tests ─────────────────────────────────────────────────────────────────────
enable_testing()
add_executable(tests
    test/test_black_scholes.cpp
    test/test_monte_carlo.cpp
    test/test_greeks.cpp
)
target_link_libraries(tests PRIVATE pricer_lib GTest::gtest_main)
add_test(NAME unit_tests COMMAND tests)
