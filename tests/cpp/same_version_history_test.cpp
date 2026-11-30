// This test follows repairing a delta within one version at level 0 and level 1
//
// 1. Insert nodes 0 and 1 at version 0 so node 0 starts with adjacency [1]
// 2. Insert node 2 at version 1 so node 0 becomes [1, 2] and a reverse delta saves version 0
// 3. Insert node 3 at version 1 so pruning changes node 0 to [3, 2] and rebases the same delta
// 4. Confirm version 0 still reconstructs [1] without adding a historical record
// 5. Repeat the same transition at level 1
// The upper-level fixture also validates stable newest stored topology through checkIntegrity

#include "../../hnswlib/hnswlib.h"
#include <cstdlib>
#include <iostream>
#include <vector>

// Prints each assertion result and exits immediately when a regression is found
static void require_true(bool expression, const char *message) {
    std::cout << (expression ? "PASS: " : "FAIL: ") << message << "\n";
    if (!expression) {
        std::exit(1);
    }
}

// Runs the most recent topology assertions, and prints SKIP instead of PASS when a build
// disables assertions
static void check_integrity(hnswlib::HierarchicalNSW<float> &index, const char *message) {
#ifdef NDEBUG
    std::cout << "SKIP: " << message << " because checkIntegrity assertions are disabled\n";
#else
    index.checkIntegrity();
    std::cout << "PASS: " << message << "\n";
#endif
}

// Copy the level 0 adjacency list at the given version into result
// Clear result and return false when the version isn't available
static bool copy_level0_adjacency(hnswlib::HierarchicalNSW<float> &index,
                                  hnswlib::tableint internal_id, size_t version,
                                  std::vector<hnswlib::tableint> &result) {
    hnswlib::linklistsizeint *link_list = index.get_linklist0_version(internal_id, version);
    if (link_list == nullptr) {
        result.clear();
        return false;
    }

    size_t count = index.getListCount(link_list);
    hnswlib::tableint *neighbors = reinterpret_cast<hnswlib::tableint *>(link_list + 1);
    result.assign(neighbors, neighbors + count);
    return true;
}

// Copy an upper adjacency into result using the same pattern as level 0
static bool copy_upper_adjacency(hnswlib::HierarchicalNSW<float> &index,
                                 hnswlib::tableint internal_id, int level, size_t version,
                                 std::vector<hnswlib::tableint> &result) {
    hnswlib::linklistsizeint *link_list = index.get_linklist_version(internal_id, level, version);
    if (link_list == nullptr) {
        result.clear();
        return false;
    }

    size_t count = index.getListCount(link_list);
    hnswlib::tableint *neighbors = reinterpret_cast<hnswlib::tableint *>(link_list + 1);
    result.assign(neighbors, neighbors + count);
    return true;
}

// Print the internal node IDs in an adjacency list
static void print_adjacency(const std::vector<hnswlib::tableint> &adjacency) {
    std::cout << "[";
    for (size_t i = 0; i < adjacency.size(); i++) {
        if (i != 0) {
            std::cout << ", ";
        }
        std::cout << adjacency[i];
    }
    std::cout << "]";
}

// Run the same deterministic four point transition at level 0 and level 1
int main() {
    const size_t dimensions = 1;
    const size_t M = 1;
    const size_t ef_construction = 4;
    const std::vector<float> points = {
        0.0f, // Point 0 has the adjacency under test
        10.0f, // Point 1 is its version 0 neighbor
        1.0f, // Point 2 is its first version 1 neighbor
        -1.0f // Point 3 is its second version 1 neighbor
    };

    hnswlib::L2Space space(dimensions);
    hnswlib::HierarchicalNSW<float> index(&space, points.size(), M, ef_construction, 100);

    // Give level 0 room for two neighbors and keep every point on the layer under test
    index.mult_ = 0.0;

    // Build version 0 with node 1 as node 0's only neighbor
    index.addPoint(&points[0], 0, false, 0);
    index.addPoint(&points[1], 1, false, 0);

    // Save the starting adjacency for both later reconstruction checks
    std::vector<hnswlib::tableint> saved_version_0;
    const bool version_0_was_saved = copy_level0_adjacency(index, 0, 0, saved_version_0);
    require_true(version_0_was_saved, "version 0 is available before version 1 begins");
    require_true(saved_version_0 == std::vector<hnswlib::tableint>{1},
                 "version 0 starts with adjacency [1]");

    // Create the first version 1 adjacency and save version 0 as a reverse delta
    index.addPoint(&points[2], 2, false, 1);

    // Confirm the most recent list in slot 0 is [1, 2] while history still reconstructs version 0
    std::vector<hnswlib::tableint> early_version_1;
    const bool early_version_1_was_read = copy_level0_adjacency(index, 0, 1, early_version_1);
    require_true(early_version_1_was_read && index.get_slot0_version(0) == 1,
                 "point 2 transitions node 0 to version 1");
    require_true(early_version_1 == std::vector<hnswlib::tableint>{1, 2},
                 "early version 1 has adjacency [1, 2]");

    std::vector<hnswlib::tableint> version_0_after_first_mutation;
    const bool version_0_survived_first_mutation =
        copy_level0_adjacency(index, 0, 0, version_0_after_first_mutation) &&
        version_0_after_first_mutation == saved_version_0;
    require_true(version_0_survived_first_mutation,
                 "version 0 remains unchanged after the first version 1 mutation");

    // Save the retained version and count so repair cannot append another reverse delta
    const hnswlib::version_t saved_history_version =
        index.get_entry_version(index.history_record(index.get_historical_list(0), 0));
    hnswlib::adjlist_slot_t count_after_first_mutation = index.get_historical_count(0);

    // Fill and prune node 0's adjacency again at version 1 so the existing delta is rebased
    index.addPoint(&points[3], 3, false, 1);

    // Confirm the fixture stayed on level 0 so upper connections can't change the
    // expected adjacency
    require_true(index.maxlevel_ == 0, "the level 0 fixture didn't create an upper layer");

    for (size_t internal_id = 0; internal_id < points.size(); internal_id++) {
        if (index.element_levels_[internal_id] != 0) {
            std::cerr << "FAIL: node " << internal_id << " unexpectedly has an upper layer\n";
            return 1;
        }
    }

    // Read the final version 1 adjacency and reconstruct version 0 through the rebased delta
    std::vector<hnswlib::tableint> final_version_1;
    const bool final_version_1_is_correct = copy_level0_adjacency(index, 0, 1, final_version_1) &&
                                            final_version_1 == std::vector<hnswlib::tableint>{3, 2};
    require_true(final_version_1_is_correct, "point 3 changes version 1 adjacency to [3, 2]");

    std::vector<hnswlib::tableint> reconstructed_version_0;
    const bool version_0_was_reconstructed =
        copy_level0_adjacency(index, 0, 0, reconstructed_version_0);
    require_true(version_0_was_reconstructed, "version 0 remains inside the retention window");

    // Print the full transition together for direct comparison with the opening sequence
    std::cout << "Saved version 0:         ";
    print_adjacency(saved_version_0);

    std::cout << "\nEarly version 1:         ";
    print_adjacency(early_version_1);

    std::cout << "\nFinal version 1:         ";
    print_adjacency(final_version_1);

    std::cout << "\nReconstructed version 0: ";
    print_adjacency(reconstructed_version_0);

    std::cout << "\n";

    require_true(reconstructed_version_0 == saved_version_0,
                 "version 0 adjacency survived both version 1 mutations");

    // Confirm the repair within one version changed only the newest delta
    const bool level_0_history_is_unchanged =
        index.get_slot0_version(0) == 1 &&
        index.get_entry_version(index.history_record(index.get_historical_list(0), 0)) ==
            saved_history_version &&
        index.get_historical_count(0) == count_after_first_mutation;
    require_true(level_0_history_is_unchanged,
                 "the second version 1 mutation preserves retained history order");

    // Repeat the same four point sequence at level 1 to cover upper level history
    // M=2 gives the upper level room for two neighbors, and the explicit level
    // argument forces all four points onto the layer under test
    const std::vector<float> upper_points = {0.0f, 10.0f, 1.0f, -1.0f};
    hnswlib::L2Space upper_space(dimensions);
    hnswlib::HierarchicalNSW<float> upper_index(&upper_space, upper_points.size(), 2,
                                                ef_construction, 100);

    // Build the same [1] to [1, 2] transition at level 1
    upper_index.addPoint(&upper_points[0], 0, 1, 0);
    upper_index.addPoint(&upper_points[1], 1, 1, 0);
    upper_index.addPoint(&upper_points[2], 2, 1, 1);

    // Confirm the intermediate most recent adjacency list and retained version 0 state
    std::vector<hnswlib::tableint> upper_early_version_1;
    std::vector<hnswlib::tableint> upper_version_0_after_first_mutation;
    const bool upper_early_version_1_was_read =
        copy_upper_adjacency(upper_index, 0, 1, 1, upper_early_version_1);
    const bool upper_version_0_was_reconstructed =
        copy_upper_adjacency(upper_index, 0, 1, 0, upper_version_0_after_first_mutation);
    const bool upper_history_after_first_mutation_is_correct =
        upper_early_version_1_was_read &&
        upper_early_version_1 == std::vector<hnswlib::tableint>{1, 2} &&
        upper_version_0_was_reconstructed &&
        upper_version_0_after_first_mutation == std::vector<hnswlib::tableint>{1};
    require_true(upper_history_after_first_mutation_is_correct,
                 "level 1 history remains correct after the first version 1 mutation");

    // Save the upper retained version and count for the same repair checks used at level 0
    const hnswlib::version_t upper_history_version = upper_index.get_entry_version(
        upper_index.history_record(upper_index.get_upper_historical_list(0, 1), 0));
    hnswlib::adjlist_slot_t upper_count = upper_index.get_upper_historical_count(0, 1);

    // The second version 1 insertion changes the most recent upper adjacency list and
    // rebases the existing delta without adding another historical version
    upper_index.addPoint(&upper_points[3], 3, 1, 1);

    // Confirm the final level 1 adjacency and reconstructed version 0 adjacency
    std::vector<hnswlib::tableint> upper_final_version_1;
    std::vector<hnswlib::tableint> upper_reconstructed_version_0;
    const bool upper_final_version_1_was_read =
        copy_upper_adjacency(upper_index, 0, 1, 1, upper_final_version_1);
    const bool upper_version_0_was_reconstructed_again =
        copy_upper_adjacency(upper_index, 0, 1, 0, upper_reconstructed_version_0);
    const bool upper_history_after_second_mutation_is_correct =
        upper_final_version_1_was_read &&
        upper_final_version_1 == std::vector<hnswlib::tableint>{3, 2} &&
        upper_version_0_was_reconstructed_again &&
        upper_reconstructed_version_0 == std::vector<hnswlib::tableint>{1};
    require_true(upper_history_after_second_mutation_is_correct,
                 "level 1 adjacency survived both version 1 mutations");

    // Confirm the second repair within one version didn't add upper level history
    const bool level_1_history_is_unchanged =
        upper_index.get_upper_slot0_version(0, 1) == 1 &&
        upper_index.get_entry_version(upper_index.history_record(
            upper_index.get_upper_historical_list(0, 1), 0)) == upper_history_version &&
        upper_index.get_upper_historical_count(0, 1) == upper_count;
    require_true(level_1_history_is_unchanged,
                 "the second version 1 mutation doesn't advance the level 1 history");
    check_integrity(
        upper_index,
        "checkIntegrity validates current topology after upper-level same-version repair");
    return 0;
}
