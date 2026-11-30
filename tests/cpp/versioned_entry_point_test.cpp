// Focused regressions for versioned entry points and snapshot consistency
//
// This file contains five cases, each described above its own test function
//
// 1. Historical searches use the entry point and level from their queried version
// 2. Versions that don't replace the entry point reuse one retained record
// 3. Discarded entry point history raises the minimum valid version
// 4. Save and load preserve the most recent and retained entry points
// 5. Relaxed and strict searches respond differently to discarded node history
// Every case also validates its final newest stored topology through checkIntegrity

#include "../../hnswlib/hnswlib.h"

#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <queue>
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

// Allows every candidate so the test only checks which entry point the search uses
class TestStopCondition : public hnswlib::BaseSearchStopCondition<float> {
  public:
    // Keeps no results of its own, so the search's own result set is used
    void add_point_to_result(hnswlib::labeltype label, const void *datapoint,
                             float distance) override {}
    // Keeps no results of its own, so there is nothing to remove
    void remove_point_from_result(hnswlib::labeltype label, const void *datapoint,
                                  float distance) override {}
    // Never stops early, so the search runs until its candidates run out
    bool should_stop_search(float candidate_distance, float lower_bound) override {
        return false;
    }
    // Considers every candidate
    bool should_consider_candidate(float distance, float lower_bound) override {
        return true;
    }
    // Never trims the result set
    bool should_remove_extra() override {
        return false;
    }
    // Keeps every result
    void filter_results(std::vector<std::pair<float, hnswlib::labeltype>> &candidates) override {}
};

// Example:
//   Version 0 uses node 0 as its entry point at level 1
//   Version 1 replaces node 0 with node 3 as the entry point at level 3
//   A version 0 search must still start from node 0 at level 1
static void test_historical_entry_point() {
    hnswlib::L2Space space(1);
    hnswlib::HierarchicalNSW<float> index(&space, 8, 2, 10, 100);
    index.setEf(8);

    // Use simple one dimensional points and choose each level directly
    // so the graph always has the same shape
    float points[] = {0.0f, 10.0f, 1.0f, 2.0f};

    // Version 0 starts from node 0 at level 1. The equal level second node
    // doesn't replace it as the entry point
    index.addPoint(&points[0], 0, 1, 0);
    index.addPoint(&points[1], 1, 1, 0);
    hnswlib::tableint version_0_entry_point = index.enterpoint_node_;
    require_true(version_0_entry_point == 0 && index.element_levels_[version_0_entry_point] == 1,
                 "version 0 has the expected level 1 entry point");

    // Add two higher level nodes in version 1 so its entry point moves from node 0
    // to node 2 and then node 3, while node 0 is saved only once for version 0
    index.addPoint(&points[2], 2, 2, 1);
    index.addPoint(&points[3], 3, 3, 1);

    // Confirm node 3 is now the entry point and only node 0 was added to history
    require_true(index.enterpoint_node_ == 3 && index.maxlevel_ == 3,
                 "same version replacements leave node 3 as the entry point");

    const bool version_0_entry_point_is_retained =
        index.enterpoint_version_ == 1 && index.historical_entry_point_count_ == 1 &&
        index.historical_entry_points_[0].version == 0 &&
        index.historical_entry_points_[0].node == version_0_entry_point;
    require_true(version_0_entry_point_is_retained,
                 "same version replacements don't consume another retained record");

    // Query version 0 through each search path and confirm they use node 0 at level 1
    // even though version 1 uses node 3 as its entry point at level 3
    hnswlib::QueryStatus search_status = hnswlib::QueryStatus::ExpiredVersion;
    std::priority_queue<std::pair<float, hnswlib::labeltype>> search_result =
        index.searchKnn(&points[0], 1, &search_status, nullptr, 0);
    require_true(search_status == hnswlib::QueryStatus::Ok && !search_result.empty() &&
                     search_result.top().second == 0,
                 "searchKnn completes from the historical entry point");

    hnswlib::QueryStatus closer_status = hnswlib::QueryStatus::ExpiredVersion;
    std::vector<std::pair<float, hnswlib::labeltype>> closer_result =
        index.searchKnnCloserFirst(&points[0], 1, &closer_status, nullptr, 0);
    require_true(closer_status == hnswlib::QueryStatus::Ok && !closer_result.empty() &&
                     closer_result.front().second == 0,
                 "searchKnnCloserFirst uses the historical entry point");

    TestStopCondition stop_condition;
    hnswlib::QueryStatus stop_status = hnswlib::QueryStatus::ExpiredVersion;
    std::vector<std::pair<float, hnswlib::labeltype>> stop_result =
        index.searchStopConditionClosest(&points[0], stop_condition, &stop_status, nullptr, 0);
    require_true(stop_status == hnswlib::QueryStatus::Ok && !stop_result.empty(),
                 "searchStopConditionClosest uses the historical entry point");
    check_integrity(
        index, "checkIntegrity validates topology after same-version entry-point replacements");
}

// Example:
//   Version 0 uses node 0 as its entry point at level 3
//   Versions 1 and 2 add lower level nodes, so the entry point doesn't change
//   Version 3 changes the entry point and saves node 0 once for all three earlier versions
static void test_history_changes_only_when_entry_point_changes() {
    hnswlib::L2Space space(1);
    hnswlib::HierarchicalNSW<float> index(&space, 8, 2, 10, 100);
    index.setEf(8);

    // Keep the next two points below node 0, then place the final point above it
    // so only the final insertion changes the entry point
    float points[] = {0.0f, 2.0f, 4.0f, 6.0f};

    // Versions that don't replace the entry point don't add history records
    index.addPoint(&points[0], 0, 3, 0);
    index.addPoint(&points[1], 1, 1, 1);
    index.addPoint(&points[2], 2, 1, 2);

    // Confirm versions 1 and 2 left both the entry point and its history unchanged
    require_true(index.enterpoint_node_ == 0 && index.maxlevel_ == 3,
                 "the entry point remained unchanged across versions");
    require_true(index.enterpoint_version_ == 0 && index.historical_entry_point_count_ == 0,
                 "versions without an entry point replacement don't consume history");

    // When version 3 changes the entry point, save node 0 with the version where
    // it first became the entry point so the same record also covers versions 1 and 2
    index.addPoint(&points[3], 3, 4, 3);
    const bool previous_entry_point_is_retained = index.enterpoint_node_ == 3 &&
                                                  index.enterpoint_version_ == 3 &&
                                                  index.historical_entry_point_count_ == 1 &&
                                                  index.historical_entry_points_[0].version == 0 &&
                                                  index.historical_entry_points_[0].node == 0;
    require_true(previous_entry_point_is_retained,
                 "a replacement records only the previous entry point");

    // Version 2 didn't change the entry point, so its search should still use node 0
    // from version 0 without needing another history record
    hnswlib::QueryStatus retained_status = hnswlib::QueryStatus::ExpiredVersion;
    std::priority_queue<std::pair<float, hnswlib::labeltype>> retained_result =
        index.searchKnn(&points[0], 1, &retained_status, nullptr, 2);
    require_true(retained_status == hnswlib::QueryStatus::Ok && !retained_result.empty(),
                 "an intervening version uses the previous entry point");
    check_integrity(index,
                    "checkIntegrity validates topology after a later entry-point replacement");
}

// Example:
//   Versions 0, 1, 2 and 3 each replace the entry point with a higher level node
//   The fixed history drops the version 0 entry point while its node history remains available
//   Strict consistency rejects version 0 because it no longer has a safe starting node
static void test_entry_point_history_advances_strict_boundary() {
    hnswlib::L2Space space(1);
    const bool allow_replace_deleted = false;
    const bool strict_snapshot_consistency = true;
    hnswlib::HierarchicalNSW<float> index(&space, 4, 1, 10, 100, allow_replace_deleted,
                                          strict_snapshot_consistency);

    // Keep each new point closest to the previous entry point so later insertions don't
    // need to discard the version 0 connectivity retained on node 0
    float points[] = {0.0f, 10.0f, 11.0f, 12.0f};
    index.addPoint(&points[0], 0, 1, 0);
    index.addPoint(&points[1], 1, 2, 1);
    index.addPoint(&points[2], 2, 3, 2);

    index.addPoint(&points[3], 3, 4, 3);

    // Confirm entry point history drops node 0 while its version 0 graph state remains available
    const bool oldest_entry_point_was_discarded = index.enterpoint_node_ == 3 &&
                                                  index.enterpoint_version_ == 3 &&
                                                  index.historical_entry_point_count_ == 2 &&
                                                  index.historical_entry_points_[0].version == 1 &&
                                                  index.historical_entry_points_[0].node == 1;
    require_true(oldest_entry_point_was_discarded,
                 "entry point history discards its oldest starting node");

    const bool version_0_node_history_is_retained =
        index.find_ring_buffer_entry(0, 0) != nullptr &&
        index.find_ring_buffer_entry_higher(0, 1, 0) != nullptr;
    require_true(version_0_node_history_is_retained,
                 "version 0 node history remains available after its entry point is discarded");
    require_true(index.minimum_valid_version_ == 1,
                 "discarded entry point history advances the strict version boundary");

    // Use the strict mode selected at construction and start from the oldest entry point
    // still retained
    hnswlib::tableint entry_point = 0;
    const bool version_0_was_rejected = !index.resolveQueryEntryPoint(0, entry_point);
    const bool version_1_was_resolved = index.resolveQueryEntryPoint(1, entry_point);
    require_true(version_0_was_rejected && version_1_was_resolved && entry_point == 1,
                 "strict consistency starts at the oldest retained entry point");
    check_integrity(index, "checkIntegrity validates topology after entry-point history eviction");
}

// Example:
//   Save and reload a graph before any earlier entry point needs to be retained
//   Continue adding points until a newer version changes the entry point
//   Save and reload again, then search an earlier version from the restored history
static void test_save_and_load_entry_point_history() {
    hnswlib::L2Space space(1);
    hnswlib::HierarchicalNSW<float> index(&space, 8, 2, 10, 100);
    index.setEf(8);

    // Keep the first three versions on node 0 so the first saved graph has no history
    float points[] = {0.0f, 2.0f, 4.0f, 6.0f};
    index.addPoint(&points[0], 0, 3, 0);
    index.addPoint(&points[1], 1, 1, 1);
    index.addPoint(&points[2], 2, 1, 2);

    // Reload the unchanged entry point and confirm loading doesn't add a history record
    std::filesystem::path saved_index =
        std::filesystem::temp_directory_path() / "versioned_entry_point_save_load_test.bin";
    index.saveIndex(saved_index.string());
    require_true(std::filesystem::file_size(saved_index) == index.indexFileSize(),
                 "indexFileSize includes entry point metadata without history");

    hnswlib::HierarchicalNSW<float> loaded_without_history(&space, saved_index.string());
    const bool unchanged_entry_point_was_loaded =
        loaded_without_history.enterpoint_node_ == 0 &&
        loaded_without_history.enterpoint_version_ == 0 &&
        loaded_without_history.historical_entry_point_count_ == 0;
    require_true(unchanged_entry_point_was_loaded,
                 "save and load preserve an unchanged entry point without adding history");

    // Change the entry point after loading so node 0 becomes the retained entry point
    loaded_without_history.addPoint(&points[3], 3, 4, 3);
    loaded_without_history.saveIndex(saved_index.string());
    require_true(std::filesystem::file_size(saved_index) == loaded_without_history.indexFileSize(),
                 "indexFileSize includes the retained entry point");

    // Reload the changed entry point and confirm both its most recent and retained states
    // were restored
    hnswlib::HierarchicalNSW<float> loaded_with_history(&space, saved_index.string());
    std::filesystem::remove(saved_index);
    const bool entry_point_history_was_loaded =
        loaded_with_history.enterpoint_node_ == 3 && loaded_with_history.enterpoint_version_ == 3 &&
        loaded_with_history.historical_entry_point_count_ == 1 &&
        loaded_with_history.historical_entry_points_[0].version == 0 &&
        loaded_with_history.historical_entry_points_[0].node == 0;
    require_true(entry_point_history_was_loaded,
                 "save and load preserve the most recent and retained entry points");
    require_true(loaded_with_history.element_levels_[0] == 3,
                 "save and load preserve the retained entry point level");

    // Search version 2 through each query path to confirm they can use the restored entry point
    hnswlib::QueryStatus search_status = hnswlib::QueryStatus::ExpiredVersion;
    std::priority_queue<std::pair<float, hnswlib::labeltype>> search_result =
        loaded_with_history.searchKnn(&points[0], 1, &search_status, nullptr, 2);
    require_true(search_status == hnswlib::QueryStatus::Ok && !search_result.empty() &&
                     search_result.top().second == 0,
                 "searchKnn uses the retained entry point after load");

    hnswlib::QueryStatus closer_status = hnswlib::QueryStatus::ExpiredVersion;
    std::vector<std::pair<float, hnswlib::labeltype>> closer_result =
        loaded_with_history.searchKnnCloserFirst(&points[0], 1, &closer_status, nullptr, 2);
    require_true(closer_status == hnswlib::QueryStatus::Ok && !closer_result.empty() &&
                     closer_result.front().second == 0,
                 "searchKnnCloserFirst uses the retained entry point after load");

    TestStopCondition stop_condition;
    hnswlib::QueryStatus stop_status = hnswlib::QueryStatus::ExpiredVersion;
    std::vector<std::pair<float, hnswlib::labeltype>> stop_result =
        loaded_with_history.searchStopConditionClosest(&points[0], stop_condition, &stop_status,
                                                       nullptr, 2);
    require_true(stop_status == hnswlib::QueryStatus::Ok && !stop_result.empty(),
                 "searchStopConditionClosest uses the retained entry point after load");
    check_integrity(loaded_with_history,
                    "checkIntegrity validates entry-point topology after persistence");
}

// Example:
//   Node 1 discards its version 0 connectivity while node 0 keeps its version 0 state
//   A relaxed version 0 query can finish without expanding node 1
//   A strict version 0 query is rejected before traversal because part of its graph was discarded
//   Save and load preserve the minimum valid version while the application selects strict or
//   relaxed queries separately
static void test_relaxed_and_strict_snapshot_consistency() {
    hnswlib::L2Space space(1);
    hnswlib::HierarchicalNSW<float> index(&space, 4, 2, 10, 100);
    index.setEf(1);

    // Keep node 0 as the entry point and place node 1 far enough away that the query
    // can finish from node 0 without expanding node 1
    float points[] = {0.0f, 100.0f};
    index.addPoint(&points[0], 0, 1, 0);
    index.addPoint(&points[1], 1, 1, 0);

    // Advance only node 1 without changing its adjacency so its version 0 history expires
    // without reshaping the retained query path through node 0
    hnswlib::HierarchicalNSW<float>::PendingEviction version_1_pending =
        index.prepare_level0_eviction(1, 1, index.get_slot0_adj_list(1),
                                      index.get_entry_adj_size(index.get_slot0(1)));
    index.commit_eviction(version_1_pending);

    hnswlib::HierarchicalNSW<float>::PendingEviction version_2_pending =
        index.prepare_level0_eviction(1, 2, index.get_slot0_adj_list(1),
                                      index.get_entry_adj_size(index.get_slot0(1)));
    index.commit_eviction(version_2_pending);

    hnswlib::HierarchicalNSW<float>::PendingEviction version_3_pending =
        index.prepare_level0_eviction(1, 3, index.get_slot0_adj_list(1),
                                      index.get_entry_adj_size(index.get_slot0(1)));
    index.commit_eviction(version_3_pending);

    require_true(index.find_ring_buffer_entry(1, 0) == nullptr && index.minimum_valid_version_ == 1,
                 "discarded connectivity advances the strict version boundary");

    // Relaxed mode keeps the path based behavior and lets this query finish
    // because its traversal doesn't need the discarded node 1 connectivity
    hnswlib::QueryStatus relaxed_status = hnswlib::QueryStatus::ExpiredVersion;
    std::priority_queue<std::pair<float, hnswlib::labeltype>> relaxed_result =
        index.searchKnn(&points[0], 1, &relaxed_status, nullptr, 0);
    require_true(relaxed_status == hnswlib::QueryStatus::Ok && !relaxed_result.empty() &&
                     relaxed_result.top().second == 0,
                 "relaxed consistency completes through retained traversal state");

    // Save the graph from the relaxed index and reopen it with strict consistency
    std::filesystem::path saved_index =
        std::filesystem::temp_directory_path() / "snapshot_consistency_test.bin";
    index.saveIndex(saved_index.string());
    require_true(std::filesystem::file_size(saved_index) == index.indexFileSize(),
                 "indexFileSize matches the saved consistency graph");

    const bool nmslib_format = false;
    const size_t maximum_elements_from_file = 0;
    const bool allow_replace_deleted = false;
    const bool strict_snapshot_consistency = true;
    hnswlib::HierarchicalNSW<float> strict_index(&space, saved_index.string(), nmslib_format,
                                                 maximum_elements_from_file, allow_replace_deleted,
                                                 strict_snapshot_consistency);
    std::filesystem::remove(saved_index);
    strict_index.setEf(1);
    require_true(strict_index.minimum_valid_version_ == 1 &&
                     strict_index.strict_snapshot_consistency_,
                 "load preserves the boundary and construction selects strict consistency");

    // A strict query rejects the same version before any graph level is traversed
    strict_index.metric_hops = 0;
    strict_index.metric_distance_computations = 0;
    hnswlib::QueryStatus strict_status = hnswlib::QueryStatus::Ok;
    std::priority_queue<std::pair<float, hnswlib::labeltype>> strict_result =
        strict_index.searchKnn(&points[0], 1, &strict_status, nullptr, 0);
    require_true(strict_status == hnswlib::QueryStatus::ExpiredVersion && strict_result.empty() &&
                     strict_index.metric_hops == 0 &&
                     strict_index.metric_distance_computations == 0,
                 "strict consistency rejects an invalid version before traversal");

    // The retained version remains valid under strict consistency and uses the normal search path
    hnswlib::QueryStatus retained_status = hnswlib::QueryStatus::ExpiredVersion;
    std::priority_queue<std::pair<float, hnswlib::labeltype>> retained_result =
        strict_index.searchKnn(&points[0], 1, &retained_status, nullptr, 1);
    require_true(retained_status == hnswlib::QueryStatus::Ok && !retained_result.empty() &&
                     retained_result.top().second == 0,
                 "strict consistency accepts the earliest retained version after load");
    check_integrity(strict_index,
                    "checkIntegrity validates strict-mode topology after persistence");
}

// Runs the five cases of the comment at the top of this file.
int main() {
    // Run each example so the assertion output shows which behavior failed
    test_historical_entry_point();
    test_history_changes_only_when_entry_point_changes();
    test_entry_point_history_advances_strict_boundary();
    test_save_and_load_entry_point_history();
    test_relaxed_and_strict_snapshot_consistency();
    return 0;
}
