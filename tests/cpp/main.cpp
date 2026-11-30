// Modified from hnswlib (https://github.com/nmslib/hnswlib, commit c1b9b79a) for Rewind-HNSW by Kaisong Huang and Victor Shea, 2025 to 2026.
#include <cstdio>
#include <cstdlib>
#include <string>

// Runs the CTest cases that carry the label and whose names match the pattern, one at a time, and
// ends the program at the first failure. CTest must be started in the build directory.
static void run_tests(const char *label, const char *pattern = ".*") {
    std::string command = "ctest --parallel 1 -L \"^" + std::string(label) + "$\" -R \"" + pattern +
                          "\" --stop-on-failure --output-on-failure --no-tests=error";
    if (std::system(command.c_str()) != 0) {
        std::exit(EXIT_FAILURE);
    }
}

// Runs the sanity tests chosen by hand below, for the --custom mode.
static void run_custom_tests() {
    // Comment or uncomment the calls to choose this run's checks
    run_tests("sanity", "^history_ring_test_");
    // run_tests("sanity", "^history_query_test_");
    // run_tests("sanity", "^same_version_history_test$");
    // run_tests("sanity", "^expired_version_test$");
    // run_tests("sanity", "^versioned_entry_point_test$");
    // run_tests("sanity", "^versioned_deletion_test$");
    // run_tests("sanity", "^immutable_update_test$");
}

// Runs the sanity tests. --all, --sanity and no argument run all of them, and --custom runs the
// ones chosen in run_custom_tests. The exit code is 0 only when every test passed.
int main(int argc, char **argv) {
    if (argc > 2) {
        std::fprintf(stderr, "usage: main [--all | --sanity | --custom]\n");
        return EXIT_FAILURE;
    }

    const std::string mode = argc == 2 ? argv[1] : "--all";
    if (mode == "--all" || mode == "--sanity") {
        run_tests("sanity");
    } else if (mode == "--custom") {
        run_custom_tests();
    } else {
        std::fprintf(stderr, "usage: main [--all | --sanity | --custom]\n");
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
