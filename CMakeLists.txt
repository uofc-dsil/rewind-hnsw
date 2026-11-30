# Modified from hnswlib (https://github.com/nmslib/hnswlib, commit c1b9b79a) for Rewind-HNSW by Kaisong Huang and Victor Shea, 2025 to 2026.
cmake_minimum_required(VERSION 3.18...3.26)

project(hnswlib
    LANGUAGES CXX)

include(GNUInstallDirs)
include(CheckCXXCompilerFlag)

set(HNSW_MAX_VERSIONS 3 CACHE STRING
    "States each adjacency list keeps, including the most recent one (1 to 32768)")
if(NOT HNSW_MAX_VERSIONS MATCHES "^[1-9][0-9]?[0-9]?[0-9]?[0-9]?$" OR HNSW_MAX_VERSIONS GREATER 32768)
    message(FATAL_ERROR "HNSW_MAX_VERSIONS must be an integer from 1 to 32768")
endif()
option(HNSW_ENABLE_METRICS "Count adjacency lists read per query and their summed lengths" ON)

add_library(hnswlib INTERFACE)
add_library(hnswlib::hnswlib ALIAS hnswlib)
target_compile_features(hnswlib INTERFACE cxx_std_20)

# Use a target's HNSW_MAX_VERSIONS property if set, otherwise fall back to the cache value.
# Using a generator expression avoids defining the macro twice.
target_compile_definitions(hnswlib INTERFACE
    "HNSW_MAX_VERSIONS=$<IF:$<BOOL:$<TARGET_PROPERTY:HNSW_MAX_VERSIONS>>,$<TARGET_PROPERTY:HNSW_MAX_VERSIONS>,${HNSW_MAX_VERSIONS}>"
    "HNSW_ENABLE_METRICS=$<BOOL:${HNSW_ENABLE_METRICS}>")

target_include_directories(hnswlib INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)

# Install
install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/hnswlib
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(TARGETS hnswlib
    EXPORT hnswlibTargets)
install(EXPORT hnswlibTargets
    FILE hnswlibConfig.cmake
    NAMESPACE hnswlib::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/hnswlib)

# Examples and tests
if(CMAKE_PROJECT_NAME STREQUAL PROJECT_NAME)
    option(HNSWLIB_EXAMPLES "Build examples and tests." ON)
else()
    option(HNSWLIB_EXAMPLES "Build examples and tests." OFF)
endif()

if(HNSWLIB_EXAMPLES)
    set(CMAKE_CXX_STANDARD 20)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    set(CMAKE_CXX_EXTENSIONS OFF)

    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        set(CMAKE_CXX_FLAGS "-Ofast -DHAVE_CXX0X -openmp -fpic -ftree-vectorize")
        check_cxx_compiler_flag("-march=native" COMPILER_SUPPORT_NATIVE_FLAG)
        if(COMPILER_SUPPORT_NATIVE_FLAG)
            set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -march=native")
            message("set -march=native flag")
        endif()
    elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        set(CMAKE_CXX_FLAGS "-Ofast -lrt -DHAVE_CXX0X -march=native -fpic -w -fopenmp -ftree-vectorize -ftree-vectorizer-verbose=0")
    endif()

    # Examples
    foreach(example IN ITEMS
            example_search
            example_epsilon_search
            example_multivector_search
            example_filter
            example_mt_search
            example_mt_filter)
        add_executable(${example} examples/cpp/${example}.cpp)
        target_link_libraries(${example} hnswlib)
    endforeach()

    enable_testing()
    find_package(Threads REQUIRED)
    # Redirect temporary save/load index files created by tests into build/tmp
    file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/tmp")

    # Sanity tests compiled at fixed HNSW_MAX_VERSIONS=3
    set(sanity_single_tests
        expired_version_test
        same_version_history_test
        versioned_entry_point_test
        versioned_deletion_test
        immutable_update_test
        scratch_buffer_test
        version_edge_cases_test)
    foreach(sanity_test IN LISTS sanity_single_tests)
        add_executable(${sanity_test} tests/cpp/${sanity_test}.cpp)
        target_link_libraries(${sanity_test} hnswlib)
        set_property(TARGET ${sanity_test} PROPERTY HNSW_MAX_VERSIONS 3)
        add_test(NAME ${sanity_test} COMMAND ${sanity_test})
        set_tests_properties(${sanity_test} PROPERTIES
            LABELS sanity
            ENVIRONMENT "TMPDIR=${CMAKE_CURRENT_BINARY_DIR}/tmp")
    endforeach()
    target_link_libraries(scratch_buffer_test Threads::Threads)

    # Bounded adjacency history tests across capacities 1 to 512
    add_custom_target(history_ring_tests)
    foreach(history_capacity IN ITEMS 1 2 3 4 100 255 256 300 512)
        set(history_target history_ring_test_${history_capacity})
        add_executable(${history_target} tests/cpp/history_ring_test.cpp)
        target_link_libraries(${history_target} hnswlib)
        set_property(TARGET ${history_target} PROPERTY HNSW_MAX_VERSIONS ${history_capacity})
        target_compile_definitions(${history_target} PRIVATE
            HISTORY_TEST_MAX_VERSIONS=${history_capacity})
        add_dependencies(history_ring_tests ${history_target})
        add_test(NAME ${history_target}
            COMMAND ${history_target}
                ${CMAKE_CURRENT_BINARY_DIR}/history_ring_test_data_${history_capacity})
        set_tests_properties(${history_target} PROPERTIES LABELS sanity)
    endforeach()

    # Historical query tests: one plain binary against the release header, plus observed builds
    # across capacities 2 to 512 using a single patched build copy of hnswalg.h.
    # Replaces needle with replacement in history_query_source, failing configure unless needle
    # occurs exactly "expected" times so header edits cannot silently move an observation hook.
    function(history_query_replace expected needle replacement)
        string(LENGTH "${history_query_source}" before_length)
        string(REPLACE "${needle}" "" without_matches "${history_query_source}")
        string(LENGTH "${without_matches}" after_length)
        string(LENGTH "${needle}" needle_length)
        math(EXPR matches "(${before_length} - ${after_length}) / ${needle_length}")
        if(NOT matches EQUAL expected)
            message(FATAL_ERROR "History query observation point changed: expected ${expected} matches, found ${matches}: ${needle}")
        endif()
        string(REPLACE "${needle}" "${replacement}" history_query_source "${history_query_source}")
        set(history_query_source "${history_query_source}" PARENT_SCOPE)
    endfunction()

    set(history_query_include "${CMAKE_CURRENT_BINARY_DIR}/history_query_include")
    file(GLOB history_headers CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/hnswlib/*.h")
    foreach(history_header IN LISTS history_headers)
        get_filename_component(history_header_name "${history_header}" NAME)
        configure_file("${history_header}"
            "${history_query_include}/hnswlib/${history_header_name}" COPYONLY)
    endforeach()
    file(READ "${history_query_include}/hnswlib/hnswalg.h" history_query_source)

    # Report each level 0 adjacency list lookup to the test
    history_query_replace(1
        "inline char* find_ring_buffer_entry(tableint internal_id, version_t query_version) const {"
        "inline char* find_ring_buffer_entry(tableint internal_id, version_t query_version) const {
        return history_query_test::read(*this, internal_id, 0, query_version,
            [&] { return unobserved_level0_history(internal_id, query_version); });
    }
    inline char* unobserved_level0_history(tableint internal_id, version_t query_version) const {")
    # Report each upper level adjacency list lookup to the test
    history_query_replace(1
        "inline char* find_ring_buffer_entry_higher(tableint internal_id, int level, version_t query_version) const {"
        "inline char* find_ring_buffer_entry_higher(tableint internal_id, int level, version_t query_version) const {
        return history_query_test::read(*this, internal_id, level, query_version,
            [&] { return unobserved_upper_history(internal_id, level, query_version); });
    }
    inline char* unobserved_upper_history(tableint internal_id, int level, version_t query_version) const {")
    # Report the oldest retained version before checking for expiry
    history_query_replace(1
        "if (query_version < get_entry_version(history_record(history, history->count - 1))) return nullptr;"
        "const version_t oldest_version = get_entry_version(history_record(history, history->count - 1));
        history_query_test::record_read(oldest_version);
        if (query_version < oldest_version) return nullptr;")
    # Notify the test when reverse delta reconstruction starts applying deltas
    history_query_replace(1
        "        for (size_t position = 0; position < history->count; ++position) {\n            char* entry = history_record(history, position);"
        "        history_query_test::begin_decode();
        for (size_t position = 0; position < history->count; ++position) {
            char* entry = history_record(history, position);")
    # Report the version of each reverse delta as it is applied
    history_query_replace(1 "version_t v = get_entry_version(entry);"
        "version_t v = get_entry_version(entry);
            history_query_test::record_read(v);")
    # Notify the test before a query takes a node's shared read lock
    foreach(history_node IN ITEMS currObj current_node_id)
        if(history_node STREQUAL currObj)
            set(history_lock_count 3)
        else()
            set(history_lock_count 1)
        endif()
        history_query_replace(${history_lock_count}
            "std::shared_lock<std::shared_mutex> lock(link_list_locks_[${history_node}]);"
            "history_query_test::before_read_lock(*this, ${history_node});
                std::shared_lock<std::shared_mutex> lock(link_list_locks_[${history_node}]);")
    endforeach()
    # Notify the test once an eviction has been prepared and before slot 0 is updated
    history_query_replace(1 "        return p;\n    }"
        "        history_query_test::prepared(*this, internal_id, p.level);
        return p;
    }")
    # Notify the test once a prepared eviction has been committed to history
    history_query_replace(1
        "void commit_eviction(const PendingEviction& p) {"
        "void commit_eviction(const PendingEviction& p) {
        unobserved_commit_eviction(p);
        history_query_test::committed(p.history_owner);
    }
    void unobserved_commit_eviction(const PendingEviction& p) {")
    file(WRITE "${history_query_include}/hnswlib/hnswalg.h" "${history_query_source}")

    add_custom_target(history_query_tests)
    add_executable(history_query_test tests/cpp/history_query_test.cpp)
    target_link_libraries(history_query_test hnswlib Threads::Threads)
    set_property(TARGET history_query_test PROPERTY HNSW_MAX_VERSIONS 3)
    add_dependencies(history_query_tests history_query_test)
    add_test(NAME history_query_test_plain COMMAND history_query_test paths)
    set_tests_properties(history_query_test_plain PROPERTIES LABELS sanity)

    foreach(history_query_capacity IN ITEMS 2 3 4 100 255 256 300 512)
        set(history_query_target history_query_test_${history_query_capacity})
        add_executable(${history_query_target} tests/cpp/history_query_test.cpp)
        target_include_directories(${history_query_target} BEFORE PRIVATE "${history_query_include}")
        target_link_libraries(${history_query_target} hnswlib Threads::Threads)
        set_property(TARGET ${history_query_target} PROPERTY HNSW_MAX_VERSIONS ${history_query_capacity})
        target_compile_definitions(${history_query_target} PRIVATE
            HISTORY_QUERY_TRACE=1 HISTORY_QUERY_CAPACITY=${history_query_capacity})
        add_dependencies(history_query_tests ${history_query_target})
        foreach(history_case IN ITEMS paths expiry-upper expiry-base
                eviction-upper-retained eviction-upper-expired
                eviction-base-retained eviction-base-expired)
            add_test(NAME ${history_query_target}_${history_case}
                COMMAND ${history_query_target} ${history_case})
            set_tests_properties(${history_query_target}_${history_case} PROPERTIES
                TIMEOUT 30 LABELS sanity)
        endforeach()
    endforeach()

    # Historical results on a random graph, once with eviction (3) and once keeping all batches (8)
    add_custom_target(historical_results_tests)
    foreach(results_capacity IN ITEMS 3 8)
        set(results_target historical_results_test_${results_capacity})
        add_executable(${results_target} tests/cpp/historical_results_test.cpp)
        target_link_libraries(${results_target} hnswlib)
        set_property(TARGET ${results_target} PROPERTY HNSW_MAX_VERSIONS ${results_capacity})
        add_dependencies(historical_results_tests ${results_target})
        add_test(NAME ${results_target} COMMAND ${results_target})
        set_tests_properties(${results_target} PROPERTIES LABELS sanity)
    endforeach()

    # Allocation failure injection via GNU ld's --wrap=malloc across capacities 3, 4, and 100
    set(allocation_failure_tests)
    foreach(allocation_capacity IN ITEMS 3 4 100)
        if(allocation_capacity EQUAL 3)
            set(allocation_target history_allocation_failure_test)
        else()
            set(allocation_target history_allocation_failure_test_${allocation_capacity})
        endif()
        add_executable(${allocation_target} tests/cpp/history_allocation_failure_test.cpp)
        target_compile_options(${allocation_target} PRIVATE -fno-builtin-malloc)
        target_link_libraries(${allocation_target} hnswlib "-Wl,--wrap=malloc")
        set_property(TARGET ${allocation_target} PROPERTY HNSW_MAX_VERSIONS ${allocation_capacity})
        add_test(NAME ${allocation_target} COMMAND ${allocation_target})
        set_tests_properties(${allocation_target} PROPERTIES
            LABELS sanity
            TIMEOUT 240
            ENVIRONMENT "TMPDIR=${CMAKE_CURRENT_BINARY_DIR}/tmp")
        list(APPEND allocation_failure_tests ${allocation_target})
    endforeach()

    add_custom_target(sanity_tests)
    add_dependencies(sanity_tests
        history_ring_tests
        history_query_tests
        historical_results_tests
        ${sanity_single_tests}
        ${allocation_failure_tests})

    add_executable(main tests/cpp/main.cpp)
    add_dependencies(main sanity_tests)

    # Inherited hnswlib tests (not run by main or CTest)
    foreach(legacy_test IN ITEMS
            multivector_search_test
            epsilon_search_test
            searchKnnCloserFirst_test
            searchKnnWithFilter_test)
        add_executable(${legacy_test} tests/cpp/${legacy_test}.cpp)
        target_link_libraries(${legacy_test} hnswlib)
    endforeach()

    # Optional benchmark smoke runs (one CTest case per benchmark/experiments.json entry).
    # Off by default so plain ctest stays offline. Enable with -DHNSW_SMOKE_TESTS=ON.
    option(HNSW_SMOKE_TESTS "Register the benchmark smoke runs as CTest cases (label smoke)" OFF)
    if(HNSW_SMOKE_TESTS)
        find_package(Python3 REQUIRED COMPONENTS Interpreter)

        # Verify numpy at configure time so missing dependencies fail immediately.
        execute_process(
            COMMAND "${Python3_EXECUTABLE}" -c "import numpy"
            RESULT_VARIABLE numpy_import_result
            OUTPUT_QUIET
            ERROR_QUIET)
        if(NOT numpy_import_result EQUAL 0)
            message(FATAL_ERROR
                "HNSW_SMOKE_TESTS is ON, but ${Python3_EXECUTABLE} cannot import numpy. "
                "Install numpy for it, name a Python that has numpy with "
                "-DPython3_EXECUTABLE=<path to python3>, "
                "or turn the option off with -DHNSW_SMOKE_TESTS=OFF.")
        endif()

        # Smoke cases write into benchmark/, so RESOURCE_LOCK serializes them.
        foreach(smoke_experiment IN ITEMS
                latency-most-recent
                latency-historical
                identical-results
                memory
                history-statistics
                latency-by-target-version
                deletions
                deletions-20
                retained-versions
                retained-versions-1000
                larger-datasets
                larger-datasets-uniform
                ablation)
            add_test(NAME smoke_${smoke_experiment}
                COMMAND "${Python3_EXECUTABLE}" run.py ${smoke_experiment} --smoke
                WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/benchmark")
            set_tests_properties(smoke_${smoke_experiment} PROPERTIES
                LABELS smoke
                RESOURCE_LOCK benchmark_folder)
        endforeach()
    endif()
endif()
