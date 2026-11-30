# Builds one benchmark driver from bench.cpp. run.py configures one build directory per driver
# under bin/build/<DRIVER_NAME> with:
#
#   DRIVER_NAME          output executable name
#   DRIVER_SYSTEM        rewindhnsw, hnswlib, or tanns
#   HNSW_MAX_VERSIONS    compile-time version capacity (rewindhnsw only)

# Match the CMake minimum required by the repository README.
cmake_minimum_required(VERSION 3.18)

project(benchmark_driver LANGUAGES CXX)

# Rewind-HNSW uses this repository's hnswlib/. Upstream hnswlib and TimestampGraph are cloned into
# benchmark/.deps/ by run.py, and compiled drivers are written to benchmark/bin/.
get_filename_component(benchmark_dir "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)
get_filename_component(repository_dir "${benchmark_dir}/.." ABSOLUTE)
set(upstream_dir "${benchmark_dir}/.deps")
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${benchmark_dir}/bin")

# Compiler flags.
# Rewind-HNSW and upstream hnswlib (naive versioning, single-version HNSW) share -O3 -march=native so
# floating-point arithmetic matches and their results stay identical at the same search width.
set(OUR_FLAGS "-O3 -march=native")
set(OUR_CPP_STANDARD "c++20")
# TANNS and compressed TANNS use the release flags and C++11 standard from TANNS's
# CMakeLists.txt, plus -lrt on Linux (linked below).
string(JOIN " " TANNS_FLAGS
    -Ofast
    -DHAVE_CXX0X
    -march=native
    -fpic
    -w
    -ftree-vectorize
    -ftree-vectorizer-verbose=0)
set(TANNS_CPP_STANDARD "c++11")

# Select definitions, include directories, flags, and C++ standard per driver system.
if(DRIVER_SYSTEM STREQUAL "rewindhnsw")
    # HNSW_ENABLE_METRICS=0 disables query-time hop and distance counters during timed runs.
    set(defines BENCH_REWINDHNSW HNSW_MAX_VERSIONS=${HNSW_MAX_VERSIONS} HNSW_ENABLE_METRICS=0)
    set(include_dirs "${repository_dir}")
    set(flags "${OUR_FLAGS}")
    set(cpp_standard "${OUR_CPP_STANDARD}")
elseif(DRIVER_SYSTEM STREQUAL "hnswlib")
    # Upstream hnswlib for naive versioning and single-version HNSW, compiled with Rewind-HNSW's flags.
    set(defines BENCH_HNSWLIB)
    set(include_dirs "${upstream_dir}/hnswlib")
    set(flags "${OUR_FLAGS}")
    set(cpp_standard "${OUR_CPP_STANDARD}")
elseif(DRIVER_SYSTEM STREQUAL "tanns")
    # TANNS and compressed TANNS from TimestampGraph, which builds on upstream hnswlib.
    set(defines BENCH_TANNS)
    set(include_dirs "${upstream_dir}/hnswlib" "${upstream_dir}/TimestampGraph/src")
    set(flags "${TANNS_FLAGS}")
    set(cpp_standard "${TANNS_CPP_STANDARD}")
else()
    message(FATAL_ERROR "DRIVER_SYSTEM is \"${DRIVER_SYSTEM}\", not rewindhnsw, hnswlib or tanns.")
endif()

# Pass flags via CMAKE_CXX_FLAGS so they apply to both compiling and linking (matching a single
# g++ invocation, where -Ofast adds fast-math startup code and -pthread links pthreads). Clearing
# CMAKE_BUILD_TYPE and CMAKE_EXE_LINKER_FLAGS prevents external CXXFLAGS/LDFLAGS or default
# Release flags from altering the measured binaries.
set(CMAKE_CXX_FLAGS "${flags} -pthread -std=${cpp_standard}")
set(CMAKE_BUILD_TYPE "")
set(CMAKE_EXE_LINKER_FLAGS "")

add_executable(${DRIVER_NAME} bench.cpp)
target_compile_definitions(${DRIVER_NAME} PRIVATE ${defines})
target_include_directories(${DRIVER_NAME} PRIVATE ${include_dirs})

if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND DRIVER_SYSTEM STREQUAL "tanns")
    # Link librt when building TANNS on Linux.
    target_link_libraries(${DRIVER_NAME} PRIVATE rt)
endif()
