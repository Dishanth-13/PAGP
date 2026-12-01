cmake_minimum_required(VERSION 3.24)

# ---------------------------------------------------------------------------
# CUDA architecture must be known before the CUDA language is enabled.
# RTX 3050 Laptop GPU = Ampere, compute capability 8.6 -> sm_86.
# ---------------------------------------------------------------------------
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 86 CACHE STRING "CUDA SM architectures to build for")
endif()

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

project(ParallelComputingLab
        VERSION 0.1.0
        DESCRIPTION "Sequential vs OpenMP vs CUDA benchmarking laboratory"
        LANGUAGES CXX CUDA)

# ---------------------------------------------------------------------------
# Toolchain guard: this project targets the MSVC x64 toolchain on Windows.
# A MinGW/GCC build would produce a DLL with a different runtime and CUDA's
# nvcc does not support MinGW as host compiler, so refuse it explicitly.
# ---------------------------------------------------------------------------
set(PCL_EXPECTED_MSVC_VERSION "19.39" CACHE STRING
    "Required MSVC compiler version prefix (empty string disables the check)")

if(WIN32)
    if(NOT MSVC)
        message(FATAL_ERROR
            "pcl: Windows builds require the MSVC toolchain, but CMake selected "
            "'${CMAKE_CXX_COMPILER_ID}' (${CMAKE_CXX_COMPILER}). Run CMake from an "
            "MSVC x64 environment (scripts\\build.cmd does this).")
    endif()
    if(NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
        message(FATAL_ERROR "pcl: a 64-bit (x64) toolchain is required.")
    endif()
    if(PCL_EXPECTED_MSVC_VERSION AND
       NOT CMAKE_CXX_COMPILER_VERSION MATCHES "^${PCL_EXPECTED_MSVC_VERSION}")
        message(FATAL_ERROR
            "pcl: expected MSVC ${PCL_EXPECTED_MSVC_VERSION}.x but found "
            "${CMAKE_CXX_COMPILER_VERSION} (${CMAKE_CXX_COMPILER}).\n"
            "Several MSVC toolsets are installed; vcvars64.bat selects the NEWEST "
            "one unless called with -vcvars_ver=14.39. Use scripts\\build.cmd, or "
            "pass -DPCL_EXPECTED_MSVC_VERSION=\"\" to accept this compiler deliberately.")
    endif()
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Put the DLL and the executables in one folder so Windows finds the DLL.
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)

# ---------------------------------------------------------------------------
# Dependencies - all REQUIRED: never silently build without them.
# ---------------------------------------------------------------------------
find_package(OpenMP REQUIRED COMPONENTS CXX)
find_package(CUDAToolkit REQUIRED)

# ---------------------------------------------------------------------------
# pcl_core shared library
# ---------------------------------------------------------------------------
add_library(pcl_core SHARED
    core/common/benchmark.cpp
    core/common/validation.cpp
    core/common/random.cpp
    core/algorithms/matrix_multiplication/matrix_sequential.cpp
    core/algorithms/matrix_multiplication/matrix_openmp.cpp
    core/algorithms/matrix_multiplication/matrix_cuda.cu
    core/algorithms/reduction/reduction_sequential.cpp
    core/algorithms/reduction/reduction_openmp.cpp
    core/algorithms/reduction/reduction_cuda.cu
    core/algorithms/histogram/histogram_sequential.cpp
    core/algorithms/histogram/histogram_openmp.cpp
    core/algorithms/histogram/histogram_cuda.cu
    core/algorithms/sorting/sort_sequential.cpp
    core/algorithms/sorting/sort_openmp.cpp
    core/algorithms/sorting/sort_cuda.cu
    core/algorithms/monte_carlo/monte_carlo_sequential.cpp
    core/algorithms/monte_carlo/monte_carlo_openmp.cpp
    core/algorithms/monte_carlo/monte_carlo_cuda.cu
    core/bindings/pcl_api.cpp
    core/bindings/pcl_api_reduction.cpp
    core/bindings/pcl_api_histogram.cpp
    core/bindings/pcl_api_sorting.cpp
    core/bindings/pcl_api_monte_carlo.cpp
)

target_include_directories(pcl_core
    PUBLIC  ${CMAKE_CURRENT_SOURCE_DIR}/core/include
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/core/common
            ${CMAKE_CURRENT_SOURCE_DIR}/core/algorithms)

target_compile_definitions(pcl_core PRIVATE PCL_BUILDING_DLL)

# OpenMP flags only apply to C++ sources (the imported target uses a
# $<COMPILE_LANGUAGE:CXX> generator expression), not to .cu files.
# The CUDA runtime is linked statically -> no cudart64_*.dll needed at runtime.
target_link_libraries(pcl_core PRIVATE OpenMP::OpenMP_CXX CUDA::cudart_static)

set_target_properties(pcl_core PROPERTIES
    CUDA_RUNTIME_LIBRARY Static
    CUDA_SEPARABLE_COMPILATION OFF
    WINDOWS_EXPORT_ALL_SYMBOLS OFF)

if(MSVC)
    target_compile_options(pcl_core PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/W4 /permissive- /utf-8 /EHsc>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/W3,/utf-8,/EHsc>)
endif()
target_compile_options(pcl_core PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--Werror=cross-execution-space-call>)

# ---------------------------------------------------------------------------
# Self-test executable (uses only the public C API)
# ---------------------------------------------------------------------------
add_executable(pcl_selftest
    core/tools/pcl_selftest.cpp
    core/tools/selftest_reduction.cpp
    core/tools/selftest_histogram.cpp
    core/tools/selftest_sorting.cpp
    core/tools/selftest_monte_carlo.cpp)
target_link_libraries(pcl_selftest PRIVATE pcl_core)
if(MSVC)
    target_compile_options(pcl_selftest PRIVATE /W4 /permissive- /utf-8 /EHsc)
endif()

# ---------------------------------------------------------------------------
# Configuration summary
# ---------------------------------------------------------------------------
message(STATUS "")
message(STATUS "=========== Parallel Computing Laboratory configuration ===========")
message(STATUS "Build type          : ${CMAKE_BUILD_TYPE}")
message(STATUS "Generator           : ${CMAKE_GENERATOR}")
message(STATUS "C++ compiler        : ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}")
message(STATUS "C++ compiler path   : ${CMAKE_CXX_COMPILER}")
message(STATUS "CUDA compiler       : ${CMAKE_CUDA_COMPILER_ID} ${CMAKE_CUDA_COMPILER_VERSION}")
message(STATUS "CUDA compiler path  : ${CMAKE_CUDA_COMPILER}")
message(STATUS "CUDA host compiler  : ${CMAKE_CUDA_HOST_COMPILER}")
message(STATUS "CUDA architectures  : ${CMAKE_CUDA_ARCHITECTURES}")
message(STATUS "CUDA toolkit        : ${CUDAToolkit_VERSION} (${CUDAToolkit_BIN_DIR})")
message(STATUS "OpenMP (CXX)        : ${OpenMP_CXX_VERSION} flags='${OpenMP_CXX_FLAGS}'")
message(STATUS "Output directory    : ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}")
message(STATUS "===================================================================")
message(STATUS "")
