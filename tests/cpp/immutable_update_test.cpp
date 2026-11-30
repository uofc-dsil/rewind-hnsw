// Focused regressions for vector replacement
//
// This file contains seven independent cases
//
// 1. A vector replacement for an existing label creates a new physical node
// 2. Every public query path returns exactly one physical node for the queried version ID
// 3. A vector replacement preserves the predecessor level and leaves a retired entry
//    point traversable
// 4. A deleted external label is absent until a new physical node resurrects it
// 5. Capacity rejection leaves every observable part of the original physical node unchanged
// 6. Save and load preserve every physical node and allow another vector replacement
// 7. Two vector replacement batches preserve preceding adjacency, most recent topology,
//    reachability, accounting, and persistence
// These cases depend on the retirement version set by deletion for the predecessor's
// result visibility
// Cases 3, 4, 6, and 7 also validate newest stored topology through checkIntegrity when assertions
// are enabled
//
// updatePoint is an internal addPoint helper and has no direct-call test. Dedicated different-label
// writer overlap, repeated vector replacements of one label at one version ID, queries against a
// version ID still under construction, post-reservation rollback, admission, and reclamation remain
// outside this suite

#include "../../hnswlib/hnswlib.h"

#include <array>
#include <chrono>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <map>
#include <queue>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// Prints each assertion result and exits immediately when a regression is found
static void require_true(bool expression, const char *message) {
    std::cout << (expression ? "PASS: " : "FAIL: ") << message << "\n";
    if (!expression) {
        std::exit(1);
    }
}

// Runs the inherited most recent topology assertions, and prints SKIP instead of PASS when a build
// disables assertions
static void check_integrity(hnswlib::HierarchicalNSW<float> &index, const char *message) {
#ifdef NDEBUG
    std::cout << "SKIP: " << message << " because checkIntegrity assertions are disabled\n";
#else
    index.checkIntegrity();
    std::cout << "PASS: " << message << "\n";
#endif
}

// Read the one dimensional immutable vector stored by a physical internal ID
static float vector_value(const hnswlib::HierarchicalNSW<float> &index,
                          hnswlib::tableint internal_id) {
    float value;
    std::memcpy(&value, index.getDataByInternalId(internal_id), sizeof(value));
    return value;
}

// Check the exact retirement version of a physical node
static bool has_delete_boundary(const hnswlib::HierarchicalNSW<float> &index,
                                hnswlib::tableint internal_id, hnswlib::version_t delete_version) {
    return index.isMarkedDeleted(internal_id, delete_version) &&
           (delete_version == 0 || !index.isMarkedDeleted(internal_id, delete_version - 1));
}

// Count how many queue results expose one external label
static size_t count_label(std::priority_queue<std::pair<float, hnswlib::labeltype>> results,
                          hnswlib::labeltype expected_label) {
    size_t count = 0;
    while (!results.empty()) {
        if (results.top().second == expected_label) {
            count++;
        }
        results.pop();
    }
    return count;
}

// Count how many vector results expose one external label
static size_t count_label(const std::vector<std::pair<float, hnswlib::labeltype>> &results,
                          hnswlib::labeltype expected_label) {
    size_t count = 0;
    for (const auto &result : results) {
        if (result.second == expected_label) {
            count++;
        }
    }
    return count;
}

// Check whether queue results contain one exact external label and distance pair
static bool contains_result(std::priority_queue<std::pair<float, hnswlib::labeltype>> results,
                            hnswlib::labeltype expected_label, float expected_distance) {
    while (!results.empty()) {
        if (results.top().second == expected_label && results.top().first == expected_distance) {
            return true;
        }
        results.pop();
    }
    return false;
}

// Check whether vector results contain one exact external label and distance pair
static bool contains_result(const std::vector<std::pair<float, hnswlib::labeltype>> &results,
                            hnswlib::labeltype expected_label, float expected_distance) {
    for (const auto &result : results) {
        if (result.second == expected_label && result.first == expected_distance) {
            return true;
        }
    }
    return false;
}

// Allows every candidate so the test only checks physical node visibility
class AllowAllStopCondition : public hnswlib::BaseSearchStopCondition<float> {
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
//   Version 0 maps label 42 to an internal node that stores vector 0
//   Version 1 replaces label 42's vector with vector 10 in another internal node
//   The current label map moves to the new node while the old node retains its identity and vector
static void test_update_allocates_immutable_generation() {
    hnswlib::L2Space space(1);
    hnswlib::HierarchicalNSW<float> index(&space, 8, 2, 10, 100);
    index.mult_ = 0.0;

    float points[] = {0.0f, 100.0f, 10.0f};
    const hnswlib::labeltype logical_label = 42;
    const hnswlib::labeltype anchor_label = 99;
    hnswlib::AlgorithmInterface<float> &supported = index;

    // Create the original physical node and a second node so vector replacements take the normal
    // graph repair path
    index.addPoint(&points[0], logical_label, false, 0);
    const hnswlib::tableint old_internal_id = index.label_lookup_.at(logical_label);
    index.addPoint(&points[1], anchor_label, false, 0);

    // Perform a caller visible vector replacement and resolve the new physical node
    supported.addPoint(&points[2], logical_label, false, 1);
    const hnswlib::tableint new_internal_id = index.label_lookup_.at(logical_label);

    // A vector replacement consumes a new physical slot but doesn't add another logical label
    require_true(new_internal_id != old_internal_id,
                 "an existing label update allocates a new internal ID");
    require_true(new_internal_id > old_internal_id,
                 "the updated generation appends after its predecessor");
    require_true(index.getCurrentElementCount() == 3,
                 "the physical element count includes both generations");
    require_true(index.label_lookup_.size() == 2,
                 "the current label map contains each logical label once");

    // Both physical nodes keep the same external identity and their own immutable vectors
    require_true(index.getExternalLabel(old_internal_id) == logical_label &&
                     index.getExternalLabel(new_internal_id) == logical_label,
                 "both physical generations retain the logical label");
    require_true(vector_value(index, old_internal_id) == points[0],
                 "the old internal ID permanently retains the original vector");
    require_true(vector_value(index, new_internal_id) == points[2],
                 "the new internal ID stores the updated vector");

    // Label operations resolve to the new active physical node
    std::vector<float> current_vector = index.getDataByLabel<float>(logical_label);
    require_true(current_vector.size() == 1 && current_vector[0] == points[2],
                 "getDataByLabel returns the newest physical generation");
    require_true(index.getDeletedCount() == 1,
                 "retiring the active predecessor increments the physical deleted count once");
    require_true(has_delete_boundary(index, old_internal_id, 1),
                 "the predecessor becomes result ineligible exactly at the update version ID");
    require_true(!index.isMarkedDeleted(new_internal_id),
                 "the new physical generation remains active");
}

// Example:
//   Version 0 searches label 42 at vector 0 before its vector replacement
//   Version 1 searches the same label at vector 10 after the vector replacement
//   Every query path returns the physical node belonging to the queried completed version
static void test_queries_use_their_version_vector_generation() {
    hnswlib::L2Space space(1);
    hnswlib::HierarchicalNSW<float> index(&space, 8, 2, 10, 100);
    index.mult_ = 0.0;
    index.setEf(8);

    float points[] = {0.0f, 100.0f, 10.0f};
    const hnswlib::labeltype logical_label = 42;
    const size_t result_width = 3;
    hnswlib::AlgorithmInterface<float> &supported = index;

    // Keep a far anchor in both graph versions so historical traversal uses a normal two node graph
    index.addPoint(&points[0], logical_label, false, 0);
    index.addPoint(&points[1], 99, false, 0);
    supported.addPoint(&points[2], logical_label, false, 1);

    // searchKnn must expose exactly the original physical node before the vector
    // replacement version
    hnswlib::QueryStatus historical_status = hnswlib::QueryStatus::ExpiredVersion;
    std::priority_queue<std::pair<float, hnswlib::labeltype>> historical_results =
        index.searchKnn(&points[0], result_width, &historical_status, nullptr, 0);
    require_true(historical_status == hnswlib::QueryStatus::Ok &&
                     contains_result(historical_results, logical_label, 0.0f) &&
                     !contains_result(historical_results, logical_label, 100.0f) &&
                     count_label(historical_results, logical_label) == 1,
                 "searchKnn returns exactly the original generation before the update");

    // At the vector replacement version searchKnn must expose exactly the new physical node
    hnswlib::QueryStatus current_status = hnswlib::QueryStatus::ExpiredVersion;
    std::priority_queue<std::pair<float, hnswlib::labeltype>> current_results =
        index.searchKnn(&points[2], result_width, &current_status, nullptr, 1);
    require_true(current_status == hnswlib::QueryStatus::Ok &&
                     contains_result(current_results, logical_label, 0.0f) &&
                     !contains_result(current_results, logical_label, 100.0f) &&
                     count_label(current_results, logical_label) == 1,
                 "searchKnn returns exactly the updated generation at the update version");

    // The closer first path must apply the same exact boundary between the predecessor and the new
    // physical node
    hnswlib::QueryStatus historical_closer_status = hnswlib::QueryStatus::ExpiredVersion;
    std::vector<std::pair<float, hnswlib::labeltype>> historical_closer_results =
        index.searchKnnCloserFirst(&points[0], result_width, &historical_closer_status, nullptr, 0);
    require_true(historical_closer_status == hnswlib::QueryStatus::Ok &&
                     contains_result(historical_closer_results, logical_label, 0.0f) &&
                     !contains_result(historical_closer_results, logical_label, 100.0f) &&
                     count_label(historical_closer_results, logical_label) == 1,
                 "searchKnnCloserFirst returns exactly the original generation before the update");

    hnswlib::QueryStatus current_closer_status = hnswlib::QueryStatus::ExpiredVersion;
    std::vector<std::pair<float, hnswlib::labeltype>> current_closer_results =
        index.searchKnnCloserFirst(&points[2], result_width, &current_closer_status, nullptr, 1);
    require_true(
        current_closer_status == hnswlib::QueryStatus::Ok &&
            contains_result(current_closer_results, logical_label, 0.0f) &&
            !contains_result(current_closer_results, logical_label, 100.0f) &&
            count_label(current_closer_results, logical_label) == 1,
        "searchKnnCloserFirst returns exactly the updated generation at the update version");

    // The stop condition path also returns external labels and must exclude the other physical node
    AllowAllStopCondition historical_stop_condition;
    hnswlib::QueryStatus historical_stop_status = hnswlib::QueryStatus::ExpiredVersion;
    std::vector<std::pair<float, hnswlib::labeltype>> historical_stop_results =
        index.searchStopConditionClosest(&points[0], historical_stop_condition,
                                         &historical_stop_status, nullptr, 0);
    require_true(
        historical_stop_status == hnswlib::QueryStatus::Ok &&
            contains_result(historical_stop_results, logical_label, 0.0f) &&
            !contains_result(historical_stop_results, logical_label, 100.0f) &&
            count_label(historical_stop_results, logical_label) == 1,
        "searchStopConditionClosest returns exactly the original generation before the update");

    AllowAllStopCondition current_stop_condition;
    hnswlib::QueryStatus current_stop_status = hnswlib::QueryStatus::ExpiredVersion;
    std::vector<std::pair<float, hnswlib::labeltype>> current_stop_results =
        index.searchStopConditionClosest(&points[2], current_stop_condition, &current_stop_status,
                                         nullptr, 1);
    require_true(
        current_stop_status == hnswlib::QueryStatus::Ok &&
            contains_result(current_stop_results, logical_label, 0.0f) &&
            !contains_result(current_stop_results, logical_label, 100.0f) &&
            count_label(current_stop_results, logical_label) == 1,
        "searchStopConditionClosest returns exactly the updated generation at the update version");
}

// Example:
//   Label 42 begins as the level 2 entry point and label 99 is a level 1 node
//   Each supported vector replacement preserves its predecessor's level in a new physical node
//   The retired entry point remains the traversal anchor while results at the most recent version
//   use new physical nodes
static void test_updates_preserve_levels_and_entry_point() {
    hnswlib::L2Space space(1);
    hnswlib::HierarchicalNSW<float> index(&space, 8, 2, 10, 100);
    index.setEf(8);

    float points[] = {0.0f, 100.0f, 10.0f, 110.0f};
    const hnswlib::labeltype entry_point_label = 42;
    const hnswlib::labeltype ordinary_label = 99;
    hnswlib::AlgorithmInterface<float> &supported = index;

    // Use explicit levels only for deterministic initial physical nodes
    const hnswlib::tableint old_entry_point_id =
        index.addPoint(&points[0], entry_point_label, 2, 0);
    const hnswlib::tableint old_ordinary_id = index.addPoint(&points[1], ordinary_label, 1, 0);

    // Replace the entry point label's vector through the supported boolean parameter route
    supported.addPoint(&points[2], entry_point_label, false, 1);
    const hnswlib::tableint new_entry_point_id = index.label_lookup_.at(entry_point_label);
    require_true(new_entry_point_id != old_entry_point_id,
                 "updating the entry-point label allocates a new internal ID");
    require_true(index.element_levels_[new_entry_point_id] ==
                         index.element_levels_[old_entry_point_id] &&
                     index.element_levels_[new_entry_point_id] == 2,
                 "the entry-point label's new generation preserves its predecessor level");
    require_true(index.enterpoint_node_ == old_entry_point_id && index.maxlevel_ == 2 &&
                     index.enterpoint_version_ == 0 && index.historical_entry_point_count_ == 0,
                 "the retired predecessor remains the current traversal entry point");
    require_true(has_delete_boundary(index, old_entry_point_id, 1) &&
                     !index.isMarkedDeleted(new_entry_point_id),
                 "the entry-point predecessor retires while its new generation stays active");

    // A search at the most recent version starts from the retired anchor but returns the reachable
    // active physical node
    hnswlib::QueryStatus entry_point_status = hnswlib::QueryStatus::ExpiredVersion;
    std::priority_queue<std::pair<float, hnswlib::labeltype>> entry_point_results =
        index.searchKnn(&points[2], 3, &entry_point_status, nullptr, 1);
    require_true(entry_point_status == hnswlib::QueryStatus::Ok &&
                     contains_result(entry_point_results, entry_point_label, 0.0f) &&
                     count_label(entry_point_results, entry_point_label) == 1,
                 "current search reaches the new generation through the retired entry point");

    // Updating an ordinary label also preserves its level without changing entry-point state
    supported.addPoint(&points[3], ordinary_label, false, 2);
    const hnswlib::tableint new_ordinary_id = index.label_lookup_.at(ordinary_label);
    require_true(new_ordinary_id != old_ordinary_id,
                 "updating an ordinary label allocates a new internal ID");
    require_true(index.element_levels_[new_ordinary_id] == index.element_levels_[old_ordinary_id] &&
                     index.element_levels_[new_ordinary_id] == 1,
                 "the ordinary label's new generation preserves its predecessor level");
    require_true(index.enterpoint_node_ == old_entry_point_id && index.maxlevel_ == 2 &&
                     index.enterpoint_version_ == 0 && index.historical_entry_point_count_ == 0,
                 "an ordinary update leaves the retired entry point and its state unchanged");
    require_true(index.getCurrentElementCount() == 4 && index.getDeletedCount() == 2 &&
                     index.label_lookup_.size() == 2 &&
                     has_delete_boundary(index, old_ordinary_id, 2) &&
                     !index.isMarkedDeleted(new_ordinary_id),
                 "both updates use physical generation accounting and exact retirement boundaries");

    // Every physical ID permanently retains the vector and label it received at construction
    require_true(vector_value(index, old_entry_point_id) == points[0] &&
                     vector_value(index, new_entry_point_id) == points[2] &&
                     vector_value(index, old_ordinary_id) == points[1] &&
                     vector_value(index, new_ordinary_id) == points[3] &&
                     index.getExternalLabel(old_entry_point_id) == entry_point_label &&
                     index.getExternalLabel(new_entry_point_id) == entry_point_label &&
                     index.getExternalLabel(old_ordinary_id) == ordinary_label &&
                     index.getExternalLabel(new_ordinary_id) == ordinary_label,
                 "entry-point and ordinary generations retain immutable vectors and labels");

    hnswlib::QueryStatus ordinary_status = hnswlib::QueryStatus::ExpiredVersion;
    std::priority_queue<std::pair<float, hnswlib::labeltype>> ordinary_results =
        index.searchKnn(&points[3], 4, &ordinary_status, nullptr, 2);
    require_true(ordinary_status == hnswlib::QueryStatus::Ok &&
                     contains_result(ordinary_results, ordinary_label, 0.0f) &&
                     count_label(ordinary_results, ordinary_label) == 1,
                 "current search reaches the ordinary label's active generation");

    check_integrity(
        index, "checkIntegrity validates active update topology across inherited upper levels");
}

// Example:
//   Label 42 is visible in version 0 and retired at version 1
//   A supported add in version 2 resurrects the label by appending a new physical node
//   The old node retains its retirement version, so the label stays absent only in version 1
static void test_deleted_label_resurrection() {
    hnswlib::L2Space space(1);
    hnswlib::HierarchicalNSW<float> index(&space, 6, 2, 10, 100);
    index.setEf(8);

    float points[] = {0.0f, 100.0f, 10.0f};
    const hnswlib::labeltype logical_label = 42;
    hnswlib::AlgorithmInterface<float> &supported = index;

    // Delete a deterministic initial physical node while retaining its label mapping
    const hnswlib::tableint old_internal_id = index.addPoint(&points[0], logical_label, 1, 0);
    index.addPoint(&points[1], 99, 1, 0);
    index.markDelete(logical_label, 1);
    require_true(index.label_lookup_.at(logical_label) == old_internal_id &&
                     index.label_lookup_.size() == 2 && index.getCurrentElementCount() == 2 &&
                     index.getDeletedCount() == 1 && has_delete_boundary(index, old_internal_id, 1),
                 "terminal deletion retains the label mapping and exact physical boundary");

    bool deleted_label_lookup_was_rejected = false;
    try {
        index.getDataByLabel<float>(logical_label);
    } catch (const std::runtime_error &) {
        deleted_label_lookup_was_rejected = true;
    }
    require_true(deleted_label_lookup_was_rejected,
                 "current label lookup rejects the terminally deleted generation");

    // The supported route resurrects the external label without clearing the old marker
    bool resurrection_succeeded = true;
    try {
        supported.addPoint(&points[2], logical_label, false, 2);
    } catch (const std::runtime_error &) {
        resurrection_succeeded = false;
    }
    require_true(resurrection_succeeded,
                 "a deleted external label can be resurrected through supported addPoint");
    const hnswlib::tableint new_internal_id = index.label_lookup_.at(logical_label);
    require_true(new_internal_id > old_internal_id && index.getCurrentElementCount() == 3 &&
                     index.getDeletedCount() == 1 && index.label_lookup_.size() == 2 &&
                     index.element_levels_[new_internal_id] ==
                         index.element_levels_[old_internal_id],
                 "resurrection appends one level-preserving physical generation");
    require_true(
        index.getExternalLabel(old_internal_id) == logical_label &&
            index.getExternalLabel(new_internal_id) == logical_label &&
            vector_value(index, old_internal_id) == points[0] &&
            vector_value(index, new_internal_id) == points[2] &&
            has_delete_boundary(index, old_internal_id, 1) &&
            !index.isMarkedDeleted(new_internal_id),
        "resurrection preserves the old generation and publishes an active new generation");

    std::vector<float> current_vector = index.getDataByLabel<float>(logical_label);
    require_true(current_vector.size() == 1 && current_vector[0] == points[2],
                 "current label lookup resolves the resurrected generation");

    // Wide searches prove the original, absence, and resurrected visibility intervals exactly
    hnswlib::QueryStatus original_status = hnswlib::QueryStatus::ExpiredVersion;
    std::priority_queue<std::pair<float, hnswlib::labeltype>> original_results =
        index.searchKnn(&points[0], 3, &original_status, nullptr, 0);
    require_true(original_status == hnswlib::QueryStatus::Ok &&
                     contains_result(original_results, logical_label, 0.0f) &&
                     count_label(original_results, logical_label) == 1,
                 "the original generation remains visible before deletion");

    hnswlib::QueryStatus absent_status = hnswlib::QueryStatus::ExpiredVersion;
    std::priority_queue<std::pair<float, hnswlib::labeltype>> absent_results =
        index.searchKnn(&points[0], 3, &absent_status, nullptr, 1);
    require_true(absent_status == hnswlib::QueryStatus::Ok &&
                     count_label(absent_results, logical_label) == 0,
                 "the deleted external label is absent between deletion and resurrection");

    hnswlib::QueryStatus resurrected_status = hnswlib::QueryStatus::ExpiredVersion;
    std::priority_queue<std::pair<float, hnswlib::labeltype>> resurrected_results =
        index.searchKnn(&points[2], 3, &resurrected_status, nullptr, 2);
    require_true(resurrected_status == hnswlib::QueryStatus::Ok &&
                     contains_result(resurrected_results, logical_label, 0.0f) &&
                     count_label(resurrected_results, logical_label) == 1,
                 "the fresh generation is visible from the resurrection version");

    check_integrity(index, "checkIntegrity validates deleted-label resurrection topology");
}

// Example:
//   A capacity two index contains label 42 and an anchor, so no physical slot remains
//   Updating label 42 fails before mutation because the vector replacement needs a new internal ID
//   After resizing to capacity three, the same vector replacement succeeds as a new physical node
static void test_update_capacity_rejection_is_atomic() {
    hnswlib::L2Space space(1);
    hnswlib::HierarchicalNSW<float> index(&space, 2, 2, 10, 100);

    float points[] = {0.0f, 100.0f, 10.0f};
    const hnswlib::labeltype logical_label = 42;
    hnswlib::AlgorithmInterface<float> &supported = index;

    // Fill both physical slots with deterministic levels and snapshot all observable state
    const hnswlib::tableint old_internal_id = index.addPoint(&points[0], logical_label, 1, 0);
    index.addPoint(&points[1], 99, 1, 0);
    const size_t original_count = index.getCurrentElementCount();
    const size_t original_deleted_count = index.getDeletedCount();
    const size_t original_map_size = index.label_lookup_.size();
    const float original_vector = vector_value(index, old_internal_id);
    const bool original_marker = index.isMarkedDeleted(old_internal_id);
    const hnswlib::version_t original_slot_version = index.get_slot0_version(old_internal_id);
    const hnswlib::tableint original_entry_point = index.enterpoint_node_;
    const int original_max_level = index.maxlevel_;
    const hnswlib::version_t original_entry_point_version = index.enterpoint_version_;
    const hnswlib::adjlist_slot_t original_entry_point_history_count =
        index.historical_entry_point_count_;

    // Predictable capacity rejection must occur before any original state changes
    bool full_update_was_rejected = false;
    try {
        supported.addPoint(&points[2], logical_label, false, 1);
    } catch (const std::runtime_error &) {
        full_update_was_rejected = true;
    }
    require_true(full_update_was_rejected,
                 "an update is rejected when no fresh physical slot is available");
    require_true(index.getCurrentElementCount() == original_count &&
                     index.getDeletedCount() == original_deleted_count &&
                     index.label_lookup_.size() == original_map_size &&
                     index.label_lookup_.at(logical_label) == old_internal_id &&
                     vector_value(index, old_internal_id) == original_vector &&
                     index.isMarkedDeleted(old_internal_id) == original_marker &&
                     index.get_slot0_version(old_internal_id) == original_slot_version &&
                     index.enterpoint_node_ == original_entry_point &&
                     index.maxlevel_ == original_max_level &&
                     index.enterpoint_version_ == original_entry_point_version &&
                     index.historical_entry_point_count_ == original_entry_point_history_count,
                 "capacity rejection leaves counts, mapping, payload, marker, and entry-point "
                 "state unchanged");

    // Resizing the same object provides the one physical slot required by the vector replacement
    index.resizeIndex(3);
    supported.addPoint(&points[2], logical_label, false, 1);
    const hnswlib::tableint new_internal_id = index.label_lookup_.at(logical_label);
    require_true(new_internal_id > old_internal_id && index.getCurrentElementCount() == 3 &&
                     index.getDeletedCount() == 1 && index.label_lookup_.size() == 2 &&
                     has_delete_boundary(index, old_internal_id, 1) &&
                     !index.isMarkedDeleted(new_internal_id),
                 "the resized index appends and accounts for one new generation");
    require_true(vector_value(index, old_internal_id) == points[0] &&
                     vector_value(index, new_internal_id) == points[2] &&
                     index.element_levels_[new_internal_id] ==
                         index.element_levels_[old_internal_id],
                 "resize preserves the old vector and level while storing the update separately");
}

// Example:
//   Save a graph containing two physical nodes for label 42
//   Load it into a fresh object and restore the greatest append-only ID as the current mapping
//   A later vector replacement appends a third physical node to the loaded graph
static void test_save_load_and_post_load_update() {
    const std::string unique_name =
        "immutable_update_test-" +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".bin";
    const std::filesystem::path saved_index = std::filesystem::temp_directory_path() / unique_name;

    hnswlib::L2Space space(1);
    hnswlib::HierarchicalNSW<float> index(&space, 8, 2, 10, 100);
    index.setEf(8);

    float points[] = {0.0f, 100.0f, 10.0f, 20.0f};
    const hnswlib::labeltype logical_label = 42;
    const hnswlib::labeltype anchor_label = 99;
    hnswlib::AlgorithmInterface<float> &supported = index;

    // Build two physical nodes for one label, then save every physical node and retirement version
    const hnswlib::tableint original_internal_id = index.addPoint(&points[0], logical_label, 1, 0);
    const hnswlib::tableint anchor_internal_id = index.addPoint(&points[1], anchor_label, 1, 0);
    supported.addPoint(&points[2], logical_label, false, 1);
    const hnswlib::tableint saved_current_id = index.label_lookup_.at(logical_label);
    index.saveIndex(saved_index.string());
    require_true(std::filesystem::file_size(saved_index) == index.indexFileSize(),
                 "indexFileSize includes every saved immutable generation");

    // Load a fresh destination object before removing the run-specific temporary file
    hnswlib::HierarchicalNSW<float> loaded(&space, saved_index.string());
    loaded.setEf(8);
    std::filesystem::remove(saved_index);

    require_true(loaded.getCurrentElementCount() == 3 && loaded.getDeletedCount() == 1 &&
                     loaded.label_lookup_.size() == 2 &&
                     loaded.label_lookup_.at(logical_label) == saved_current_id &&
                     loaded.label_lookup_.at(anchor_label) == anchor_internal_id,
                 "fresh load restores physical counts and the newest current mapping");
    require_true(loaded.getExternalLabel(original_internal_id) == logical_label &&
                     loaded.getExternalLabel(saved_current_id) == logical_label &&
                     loaded.getExternalLabel(anchor_internal_id) == anchor_label &&
                     vector_value(loaded, original_internal_id) == points[0] &&
                     vector_value(loaded, saved_current_id) == points[2] &&
                     vector_value(loaded, anchor_internal_id) == points[1] &&
                     has_delete_boundary(loaded, original_internal_id, 1) &&
                     !loaded.isMarkedDeleted(saved_current_id) &&
                     !loaded.isMarkedDeleted(anchor_internal_id) &&
                     loaded.element_levels_[saved_current_id] ==
                         loaded.element_levels_[original_internal_id] &&
                     loaded.element_levels_[anchor_internal_id] == 1,
                 "fresh load preserves labels, vectors, levels, and the exact delete boundary");

    // Both topology versions retained at load expose exactly their own physical node
    hnswlib::QueryStatus original_status = hnswlib::QueryStatus::ExpiredVersion;
    std::priority_queue<std::pair<float, hnswlib::labeltype>> original_results =
        loaded.searchKnn(&points[0], 3, &original_status, nullptr, 0);
    require_true(original_status == hnswlib::QueryStatus::Ok &&
                     contains_result(original_results, logical_label, 0.0f) &&
                     count_label(original_results, logical_label) == 1,
                 "fresh load preserves the original version's vector generation");

    hnswlib::QueryStatus saved_current_status = hnswlib::QueryStatus::ExpiredVersion;
    std::priority_queue<std::pair<float, hnswlib::labeltype>> saved_current_results =
        loaded.searchKnn(&points[2], 3, &saved_current_status, nullptr, 1);
    require_true(saved_current_status == hnswlib::QueryStatus::Ok &&
                     contains_result(saved_current_results, logical_label, 0.0f) &&
                     count_label(saved_current_results, logical_label) == 1,
                 "fresh load preserves the saved current vector generation");

    // The reconstructed label mapping remains operational for another supported vector replacement
    hnswlib::AlgorithmInterface<float> &loaded_supported = loaded;
    loaded_supported.addPoint(&points[3], logical_label, false, 2);
    const hnswlib::tableint post_load_id = loaded.label_lookup_.at(logical_label);
    require_true(post_load_id > saved_current_id && loaded.getCurrentElementCount() == 4 &&
                     loaded.getDeletedCount() == 2 && loaded.label_lookup_.size() == 2 &&
                     has_delete_boundary(loaded, original_internal_id, 1) &&
                     has_delete_boundary(loaded, saved_current_id, 2) &&
                     !loaded.isMarkedDeleted(post_load_id),
                 "a post-load update appends and retires generations with exact accounting");
    require_true(vector_value(loaded, original_internal_id) == points[0] &&
                     vector_value(loaded, saved_current_id) == points[2] &&
                     vector_value(loaded, anchor_internal_id) == points[1] &&
                     vector_value(loaded, post_load_id) == points[3],
                 "a post-load update preserves every earlier vector payload");

    // Query versions 1 and 2 after the post-load vector replacement
    hnswlib::QueryStatus retained_status = hnswlib::QueryStatus::ExpiredVersion;
    std::priority_queue<std::pair<float, hnswlib::labeltype>> retained_results =
        loaded.searchKnn(&points[2], 4, &retained_status, nullptr, 1);
    require_true(retained_status == hnswlib::QueryStatus::Ok &&
                     contains_result(retained_results, logical_label, 0.0f) &&
                     count_label(retained_results, logical_label) == 1,
                 "the previous retained version still uses its saved vector generation");

    hnswlib::QueryStatus post_load_status = hnswlib::QueryStatus::ExpiredVersion;
    std::priority_queue<std::pair<float, hnswlib::labeltype>> post_load_results =
        loaded.searchKnn(&points[3], 4, &post_load_status, nullptr, 2);
    require_true(post_load_status == hnswlib::QueryStatus::Ok &&
                     contains_result(post_load_results, logical_label, 0.0f) &&
                     count_label(post_load_results, logical_label) == 1,
                 "the post-load version returns exactly its new vector generation");

    check_integrity(loaded, "checkIntegrity validates repeated update topology after persistence");
}

namespace topology_regression {

constexpr size_t DIMENSIONS = 4;
constexpr size_t INITIAL_LABEL_COUNT = 64;
constexpr size_t INDEX_CAPACITY = 96;
constexpr hnswlib::labeltype FIRST_LABEL = 1000;

using Point = std::array<float, DIMENSIONS>;
using NodeAdjacency = std::vector<std::vector<hnswlib::tableint>>;
using AdjacencySnapshot = std::vector<NodeAdjacency>;
using ActiveGenerations = std::map<hnswlib::labeltype, hnswlib::tableint>;

// What the test expects of one physical node: its label, vector, level, the version that created it
// and, once a later generation replaced it, the version that retired it.
struct PhysicalNodeExpectation {
    hnswlib::labeltype label;
    Point point;
    int level;
    hnswlib::version_t creation_version;
    bool deleted = false;
    hnswlib::version_t delete_version = 0;
};

// What apply_update_batch saw before and after one update batch, kept for the later save and
// load checks.
struct BatchResult {
    hnswlib::version_t preceding_version;
    size_t preceding_node_count;
    hnswlib::tableint preceding_entry_point;
    AdjacencySnapshot preceding_adjacency;
    ActiveGenerations preceding_active_generations;
    std::vector<hnswlib::tableint> fresh_internal_ids;
    hnswlib::tableint current_entry_point;
    AdjacencySnapshot current_adjacency;
};

// Removes only the caller-selected save file, which must not exist before the test starts
class ScopedSaveFile {
  public:
    // Takes the path, and throws when a file is already there, so the test never removes a file
    // it didn't write.
    explicit ScopedSaveFile(std::filesystem::path path) : path_(std::move(path)) {
        if (std::filesystem::exists(path_)) {
            throw std::runtime_error("Refusing to overwrite existing save path: " + path_.string());
        }
    }

    // Removes the file if the test wrote it, and ignores a missing file.
    ~ScopedSaveFile() {
        std::error_code error;
        std::filesystem::remove(path_, error);
    }

    // Returns the path of the save file.
    const std::filesystem::path &path() const {
        return path_;
    }

  private:
    std::filesystem::path path_;
};

// Prints each assertion result and throws on a failure, so ScopedSaveFile still removes the save
// file before the test exits.
static void require_true(bool expression, const std::string &message) {
    std::cout << (expression ? "PASS: " : "FAIL: ") << message << "\n";
    if (!expression) {
        throw std::runtime_error(message);
    }
}

// Fails the topology regression with a message that names the node, level or version that differs.
[[noreturn]] static void fail_with_context(const std::string &message) {
    throw std::runtime_error(message);
}

// Runs inherited most recent topology assertions, and prints SKIP instead of PASS when a build
// disables assertions
static void check_integrity(hnswlib::HierarchicalNSW<float> &index, const std::string &message) {
#ifdef NDEBUG
    std::cout << "SKIP: " << message << " because checkIntegrity assertions are disabled\n";
#else
    index.checkIntegrity();
    std::cout << "PASS: " << message << "\n";
#endif
}

// Returns a random point for the ordinal-th label of a batch at the version: random noise plus an
// offset that grows with the version, the ordinal and the dimension.
static Point make_point(std::mt19937 &generator, hnswlib::version_t version, size_t ordinal) {
    Point point{};
    for (size_t dimension = 0; dimension < DIMENSIONS; dimension++) {
        const int sample = static_cast<int>(generator() % 20001U) - 10000;
        point[dimension] = static_cast<float>(sample) / 32.0f +
                           static_cast<float>(version * 200 + ordinal * 3 + dimension);
    }
    return point;
}

// Returns true when the node's stored vector is byte for byte the expected point.
static bool stored_point_equals(const hnswlib::HierarchicalNSW<float> &index,
                                hnswlib::tableint internal_id, const Point &expected) {
    return std::memcmp(index.getDataByInternalId(internal_id), expected.data(),
                       DIMENSIONS * sizeof(float)) == 0;
}

// Copy each list immediately because a historical lookup may return thread-local
// reconstruction storage
static AdjacencySnapshot capture_adjacency(const hnswlib::HierarchicalNSW<float> &index,
                                           size_t node_count, hnswlib::version_t version) {
    AdjacencySnapshot snapshot;
    snapshot.reserve(node_count);

    for (hnswlib::tableint internal_id = 0; internal_id < node_count; internal_id++) {
        NodeAdjacency node;
        node.reserve(static_cast<size_t>(index.element_levels_[internal_id] + 1));

        for (int level = 0; level <= index.element_levels_[internal_id]; level++) {
            hnswlib::linklistsizeint *header =
                index.get_linklist_at_level_version(internal_id, level, version);
            if (header == nullptr) {
                std::ostringstream message;
                message << "missing adjacency for internal ID " << internal_id << " at level "
                        << level << " and version ID " << version;
                fail_with_context(message.str());
            }

            const size_t degree = index.getListCount(header);
            const hnswlib::tableint *neighbors =
                reinterpret_cast<const hnswlib::tableint *>(header + 1);
            node.emplace_back(neighbors, neighbors + degree);
        }
        snapshot.push_back(std::move(node));
    }

    return snapshot;
}

// Fails unless the two snapshots hold the same nodes, levels and ordered neighbors, and prints PASS
// with the message when they do.
static void require_same_adjacency(const AdjacencySnapshot &expected,
                                   const AdjacencySnapshot &actual, hnswlib::version_t version,
                                   const std::string &message) {
    if (expected.size() != actual.size()) {
        fail_with_context("physical node count changed while comparing " + message);
    }

    for (size_t internal_id = 0; internal_id < expected.size(); internal_id++) {
        if (expected[internal_id].size() != actual[internal_id].size()) {
            std::ostringstream detail;
            detail << "level count changed for internal ID " << internal_id
                   << " while comparing version ID " << version;
            fail_with_context(detail.str());
        }

        for (size_t level = 0; level < expected[internal_id].size(); level++) {
            if (expected[internal_id][level] != actual[internal_id][level]) {
                std::ostringstream detail;
                detail << "ordered adjacency changed for internal ID " << internal_id
                       << " at level " << level << " and version ID " << version;
                fail_with_context(detail.str());
            }
        }
    }

    require_true(true, message);
}

// Fails if a node created by the batch has an adjacency list at the preceding version, and prints
// PASS with the message when none has.
static void
require_absent_from_preceding_version(const hnswlib::HierarchicalNSW<float> &index,
                                      const std::vector<hnswlib::tableint> &fresh_internal_ids,
                                      hnswlib::version_t preceding_version,
                                      const std::string &message) {
    for (hnswlib::tableint internal_id : fresh_internal_ids) {
        for (int level = 0; level <= index.element_levels_[internal_id]; level++) {
            if (index.get_linklist_at_level_version(internal_id, level, preceding_version) !=
                nullptr) {
                std::ostringstream detail;
                detail << "fresh internal ID " << internal_id << " exposed adjacency at level "
                       << level << " for preceding version ID " << preceding_version;
                fail_with_context(detail.str());
            }
        }
    }

    require_true(true, message);
}

// Fails unless the index's counts, capacity, labels, levels, vectors and delete boundaries are the
// expected ones, and every current label maps to its live generation. Prints PASS when they are.
static void verify_physical_state(hnswlib::HierarchicalNSW<float> &index,
                                  const std::vector<PhysicalNodeExpectation> &expected_nodes,
                                  const ActiveGenerations &current_generations,
                                  hnswlib::version_t current_version, const std::string &message) {
    size_t expected_deleted_count = 0;
    for (const PhysicalNodeExpectation &expected : expected_nodes) {
        expected_deleted_count += expected.deleted ? 1 : 0;
    }

    if (index.getCurrentElementCount() != expected_nodes.size() ||
        index.getDeletedCount() != expected_deleted_count ||
        index.getMaxElements() != INDEX_CAPACITY ||
        index.getMaxElements() - index.getCurrentElementCount() !=
            INDEX_CAPACITY - expected_nodes.size() ||
        index.label_lookup_.size() != INITIAL_LABEL_COUNT) {
        fail_with_context("physical counts, label count, or capacity differ while checking " +
                          message);
    }

    for (hnswlib::tableint internal_id = 0; internal_id < expected_nodes.size(); internal_id++) {
        const PhysicalNodeExpectation &expected = expected_nodes[internal_id];
        if (index.getExternalLabel(internal_id) != expected.label ||
            index.element_levels_[internal_id] != expected.level ||
            !stored_point_equals(index, internal_id, expected.point) ||
            index.isMarkedDeleted(internal_id) != expected.deleted) {
            std::ostringstream detail;
            detail << "immutable node state differs for internal ID " << internal_id
                   << " while checking " << message;
            fail_with_context(detail.str());
        }

        if (expected.deleted &&
            (!index.isMarkedDeleted(internal_id, expected.delete_version) ||
             (expected.delete_version > 0 &&
              index.isMarkedDeleted(internal_id, expected.delete_version - 1)))) {
            std::ostringstream detail;
            detail << "delete boundary differs for internal ID " << internal_id
                   << " while checking " << message;
            fail_with_context(detail.str());
        }
    }

    for (const auto &[label, internal_id] : current_generations) {
        const auto found = index.label_lookup_.find(label);
        if (found == index.label_lookup_.end() || found->second != internal_id ||
            index.isMarkedDeleted(internal_id, current_version)) {
            std::ostringstream detail;
            detail << "current mapping differs for external label " << label << " while checking "
                   << message;
            fail_with_context(detail.str());
        }
    }

    require_true(true, message);
}

// Fails unless, at the version, each node created by then is deleted exactly when expected and each
// label has exactly one node a query may return, the one in active_generations. Prints PASS
// when so.
static void verify_temporal_generations(const hnswlib::HierarchicalNSW<float> &index,
                                        const std::vector<PhysicalNodeExpectation> &expected_nodes,
                                        const ActiveGenerations &active_generations,
                                        hnswlib::version_t version, const std::string &message) {
    std::map<hnswlib::labeltype, size_t> eligible_counts;

    for (hnswlib::tableint internal_id = 0; internal_id < expected_nodes.size(); internal_id++) {
        const PhysicalNodeExpectation &expected = expected_nodes[internal_id];
        if (expected.creation_version > version) {
            continue;
        }

        const bool expected_deleted = expected.deleted && version >= expected.delete_version;
        if (index.isMarkedDeleted(internal_id, version) != expected_deleted) {
            std::ostringstream detail;
            detail << "temporal deletion visibility differs for internal ID " << internal_id
                   << " at version ID " << version;
            fail_with_context(detail.str());
        }

        if (!expected_deleted) {
            eligible_counts[expected.label]++;
            const auto active = active_generations.find(expected.label);
            if (active == active_generations.end() || active->second != internal_id) {
                std::ostringstream detail;
                detail << "unexpected result-eligible generation for external label "
                       << expected.label << " at version ID " << version;
                fail_with_context(detail.str());
            }
        }
    }

    for (const auto &[label, internal_id] : active_generations) {
        if (eligible_counts[label] != 1 || internal_id >= expected_nodes.size()) {
            std::ostringstream detail;
            detail << "external label " << label
                   << " doesn't have exactly one eligible generation at version ID " << version;
            fail_with_context(detail.str());
        }
    }

    require_true(true, message);
}

// Fails if a list in the snapshot is over its level's degree limit or names a node that doesn't
// exist, itself, a node without that level, or one node twice. Prints PASS when none does.
static void validate_adjacency(const hnswlib::HierarchicalNSW<float> &index,
                               const AdjacencySnapshot &snapshot, const std::string &message) {
    for (hnswlib::tableint source = 0; source < snapshot.size(); source++) {
        for (size_t level = 0; level < snapshot[source].size(); level++) {
            const std::vector<hnswlib::tableint> &neighbors = snapshot[source][level];
            const size_t degree_limit = level == 0 ? index.maxM0_ : index.maxM_;
            if (neighbors.size() > degree_limit) {
                std::ostringstream detail;
                detail << "degree limit exceeded by internal ID " << source << " at level "
                       << level;
                fail_with_context(detail.str());
            }

            std::set<hnswlib::tableint> unique_neighbors;
            for (hnswlib::tableint target : neighbors) {
                if (target >= snapshot.size() || target == source ||
                    index.element_levels_[target] < static_cast<int>(level) ||
                    !unique_neighbors.insert(target).second) {
                    std::ostringstream detail;
                    detail << "invalid adjacency entry " << source << " to " << target
                           << " at level " << level;
                    fail_with_context(detail.str());
                }
            }
        }
    }

    require_true(true, message);
}

// Explore level 0 without excluding retired nodes because they remain valid routing nodes
static void verify_active_reachability(const hnswlib::HierarchicalNSW<float> &index,
                                       const AdjacencySnapshot &snapshot,
                                       const ActiveGenerations &active_generations,
                                       hnswlib::version_t version, const std::string &message) {
    hnswlib::tableint entry_point;
    if (!index.resolveQueryEntryPoint(version, entry_point) || entry_point >= snapshot.size()) {
        fail_with_context("could not resolve an entry point while checking " + message);
    }

    std::vector<bool> visited(snapshot.size(), false);
    std::queue<hnswlib::tableint> pending;
    visited[entry_point] = true;
    pending.push(entry_point);

    while (!pending.empty()) {
        const hnswlib::tableint source = pending.front();
        pending.pop();
        for (hnswlib::tableint target : snapshot[source][0]) {
            if (!visited[target]) {
                visited[target] = true;
                pending.push(target);
            }
        }
    }

    for (const auto &[label, internal_id] : active_generations) {
        if (internal_id >= visited.size() || !visited[internal_id] ||
            index.isMarkedDeleted(internal_id, version)) {
            std::ostringstream detail;
            detail << "active generation for external label " << label
                   << " isn't reachable at version ID " << version;
            fail_with_context(detail.str());
        }
    }

    require_true(true, message);
}

// Replaces the vectors of eight labels at the version, one public call each, then checks that the
// preceding version still reads its own adjacency, entry point and generations, and that the new
// version is valid. Returns what it saw for the later checks.
static BatchResult apply_update_batch(hnswlib::HierarchicalNSW<float> &index,
                                      hnswlib::AlgorithmInterface<float> &supported,
                                      hnswlib::version_t version,
                                      const std::array<size_t, 8> &label_offsets,
                                      std::mt19937 &point_generator,
                                      std::vector<PhysicalNodeExpectation> &expected_nodes,
                                      ActiveGenerations &current_generations) {
    BatchResult result;
    result.preceding_version = version - 1;
    result.preceding_node_count = expected_nodes.size();
    if (!index.resolveQueryEntryPoint(result.preceding_version, result.preceding_entry_point)) {
        fail_with_context(
            "the preceding version has no applicable entry point before its update batch");
    }
    result.preceding_adjacency =
        capture_adjacency(index, result.preceding_node_count, result.preceding_version);
    result.preceding_active_generations = current_generations;

    for (size_t ordinal = 0; ordinal < label_offsets.size(); ordinal++) {
        const hnswlib::labeltype label = FIRST_LABEL + label_offsets[ordinal];
        const hnswlib::tableint predecessor = current_generations.at(label);
        const Point update_point = make_point(point_generator, version, ordinal);

        // Each public call completes before the next distinct label begins
        supported.addPoint(update_point.data(), label, false, version);
        const hnswlib::tableint fresh_internal_id = index.label_lookup_.at(label);
        if (fresh_internal_id != expected_nodes.size() || fresh_internal_id == predecessor) {
            fail_with_context("an update didn't append the expected fresh internal ID");
        }

        expected_nodes[predecessor].deleted = true;
        expected_nodes[predecessor].delete_version = version;
        expected_nodes.push_back({
            label,
            update_point,
            expected_nodes[predecessor].level,
            version,
        });
        current_generations[label] = fresh_internal_id;
        result.fresh_internal_ids.push_back(fresh_internal_id);
    }

    const AdjacencySnapshot reconstructed_preceding =
        capture_adjacency(index, result.preceding_node_count, result.preceding_version);
    require_same_adjacency(
        result.preceding_adjacency, reconstructed_preceding, result.preceding_version,
        "the preceding version retains its complete ordered adjacency after the update batch");
    require_absent_from_preceding_version(
        index, result.fresh_internal_ids, result.preceding_version,
        "fresh generations expose no adjacency in the preceding version");

    hnswlib::tableint reconstructed_entry_point;
    require_true(
        index.resolveQueryEntryPoint(result.preceding_version, reconstructed_entry_point) &&
            reconstructed_entry_point == result.preceding_entry_point,
        "the preceding version retains its applicable entry point after the update batch");

    result.current_adjacency = capture_adjacency(index, expected_nodes.size(), version);
    if (!index.resolveQueryEntryPoint(version, result.current_entry_point)) {
        fail_with_context(
            "the newest version has no applicable entry point after its update batch");
    }
    validate_adjacency(index, result.current_adjacency,
                       "newest adjacency satisfies degree and internal ID rules");
    verify_temporal_generations(
        index, expected_nodes, result.preceding_active_generations, result.preceding_version,
        "the preceding version has exactly one eligible generation per external label");
    verify_temporal_generations(
        index, expected_nodes, current_generations, version,
        "the newest version has exactly one eligible generation per external label");
    verify_active_reachability(
        index, reconstructed_preceding, result.preceding_active_generations,
        result.preceding_version,
        "the preceding version reaches every active generation through physical routing nodes");
    verify_active_reachability(
        index, result.current_adjacency, current_generations, version,
        "the newest version reaches every active generation through physical routing nodes");
    verify_physical_state(index, expected_nodes, current_generations, version,
                          "immutable vectors, levels, deletion boundaries, mappings, counts, and "
                          "capacity are correct");
    check_integrity(index, "checkIntegrity validates newest topology after the update batch");

    return result;
}

// The level the initial build gives the node of a label offset: 3 for the entry point, 2 and 1 for
// the next two, 0 for every other.
static int initial_level(size_t offset) {
    const int first_levels[] = {3, 2, 1};
    if (offset < 3) {
        return first_levels[offset];
    }
    return 0;
}

// Case 7: builds 64 labels at version 0, applies two update batches, then saves, loads and checks
// the loaded copy the same way.
static void run_topology_regression(const std::filesystem::path &save_path) {
    ScopedSaveFile saved_index(save_path);
    hnswlib::L2Space space(DIMENSIONS);
    hnswlib::HierarchicalNSW<float> index(&space, INDEX_CAPACITY, 8, 80, 20260903);
    index.setEf(INDEX_CAPACITY);
    index.mult_ = 0.0;

    std::mt19937 point_generator(20260903);
    std::vector<PhysicalNodeExpectation> expected_nodes;
    expected_nodes.reserve(INDEX_CAPACITY);
    ActiveGenerations current_generations;

    // Build one deterministic entry point, two other higher-level nodes, and 61 level 0 nodes
    for (size_t offset = 0; offset < INITIAL_LABEL_COUNT; offset++) {
        const hnswlib::labeltype label = FIRST_LABEL + offset;
        const Point point = make_point(point_generator, 0, offset);
        const int requested_level = initial_level(offset);
        const hnswlib::tableint internal_id =
            index.addPoint(point.data(), label, requested_level, 0);
        if (internal_id != offset) {
            fail_with_context("initial construction didn't allocate consecutive internal IDs");
        }

        expected_nodes.push_back({label, point, requested_level, 0});
        current_generations[label] = internal_id;
    }

    require_true(
        index.enterpoint_node_ == 0 && index.maxlevel_ == 3 && index.element_levels_[0] == 3 &&
            index.element_levels_[1] == 2 && index.element_levels_[2] == 1 &&
            index.element_levels_[3] == 0,
        "initial construction has the expected entry-point, higher-level, and level 0 labels");
    verify_physical_state(
        index, expected_nodes, current_generations, 0,
        "initial labels, vectors, levels, mappings, counts, and capacity are correct");
    verify_temporal_generations(index, expected_nodes, current_generations, 0,
                                "initial labels each have exactly one eligible generation");
    const AdjacencySnapshot initial_adjacency = capture_adjacency(index, expected_nodes.size(), 0);
    validate_adjacency(index, initial_adjacency,
                       "initial adjacency satisfies degree and internal ID rules");
    verify_active_reachability(index, initial_adjacency, current_generations, 0,
                               "initial entry point reaches every active generation");
    check_integrity(index, "checkIntegrity validates initial newest topology");

    hnswlib::AlgorithmInterface<float> &supported = index;
    const BatchResult version_1 =
        apply_update_batch(index, supported, 1, {0, 1, 3, 7, 15, 31, 47, 63}, point_generator,
                           expected_nodes, current_generations);
    const BatchResult version_2 =
        apply_update_batch(index, supported, 2, {0, 2, 3, 8, 16, 32, 48, 62}, point_generator,
                           expected_nodes, current_generations);

    require_same_adjacency(
        version_1.current_adjacency, version_2.preceding_adjacency, 1,
        "the first batch's newest adjacency becomes the second batch's preceding adjacency");

    require_true(index.enterpoint_node_ == 0 && index.maxlevel_ == 3 && index.isMarkedDeleted(0, 1),
                 "the retired original entry point remains the routing entry point");
    require_true(index.element_levels_[current_generations.at(FIRST_LABEL)] == 3 &&
                     index.element_levels_[current_generations.at(FIRST_LABEL + 1)] == 2 &&
                     index.element_levels_[current_generations.at(FIRST_LABEL + 2)] == 1 &&
                     index.element_levels_[current_generations.at(FIRST_LABEL + 3)] == 0,
                 "updated entry-point, higher-level, and level 0 labels preserve their levels");

    index.saveIndex(saved_index.path().string());
    require_true(std::filesystem::file_size(saved_index.path()) == index.indexFileSize(),
                 "the saved byte count matches indexFileSize");

    hnswlib::HierarchicalNSW<float> loaded(&space, saved_index.path().string());
    loaded.setEf(INDEX_CAPACITY);

    verify_physical_state(loaded, expected_nodes, current_generations, 2,
                          "save and load preserve immutable state, mappings, counts, and capacity");

    const AdjacencySnapshot loaded_previous =
        capture_adjacency(loaded, version_2.preceding_node_count, version_2.preceding_version);
    require_same_adjacency(version_2.preceding_adjacency, loaded_previous,
                           version_2.preceding_version,
                           "save and load preserve the complete preceding ordered adjacency");
    hnswlib::tableint loaded_previous_entry_point;
    require_true(
        loaded.resolveQueryEntryPoint(version_2.preceding_version, loaded_previous_entry_point) &&
            loaded_previous_entry_point == version_2.preceding_entry_point,
        "save and load preserve the preceding version's applicable entry point");
    require_absent_from_preceding_version(
        loaded, version_2.fresh_internal_ids, version_2.preceding_version,
        "save and load keep newest generations absent from the preceding version");

    const AdjacencySnapshot loaded_current = capture_adjacency(loaded, expected_nodes.size(), 2);
    require_same_adjacency(version_2.current_adjacency, loaded_current, 2,
                           "save and load preserve the complete newest ordered adjacency");
    hnswlib::tableint loaded_current_entry_point;
    require_true(loaded.resolveQueryEntryPoint(2, loaded_current_entry_point) &&
                     loaded_current_entry_point == version_2.current_entry_point,
                 "save and load preserve the newest version's applicable entry point");
    validate_adjacency(loaded, loaded_current,
                       "loaded newest adjacency satisfies degree and internal ID rules");
    verify_temporal_generations(
        loaded, expected_nodes, version_2.preceding_active_generations, version_2.preceding_version,
        "loaded preceding version has exactly one eligible generation per external label");
    verify_temporal_generations(
        loaded, expected_nodes, current_generations, 2,
        "loaded newest version has exactly one eligible generation per external label");
    verify_active_reachability(loaded, loaded_previous, version_2.preceding_active_generations,
                               version_2.preceding_version,
                               "loaded preceding version reaches every active generation");
    verify_active_reachability(loaded, loaded_current, current_generations, 2,
                               "loaded newest version reaches every active generation");
    check_integrity(loaded, "checkIntegrity validates loaded newest topology");

    require_true(version_1.preceding_node_count == INITIAL_LABEL_COUNT &&
                     version_1.fresh_internal_ids.size() == 8 &&
                     version_2.fresh_internal_ids.size() == 8,
                 "both serial update batches appended all expected physical generations");
}

// Runs case 7 with a save file of its own in the temporary folder, and exits with code 1 on
// a failure.
static void test_update_batches_preserve_historical_topology() {
    const std::string unique_name =
        "immutable_update_topology_" +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".bin";
    try {
        run_topology_regression(std::filesystem::temp_directory_path() / unique_name);
    } catch (const std::exception &error) {
        std::cerr << "FAIL: " << error.what() << "\n";
        std::exit(1);
    }
}

} // namespace topology_regression

// Runs the seven cases of the comment at the top of this file.
int main() {
    // Run each example so the assertion output shows which behavior failed
    test_update_allocates_immutable_generation();
    test_queries_use_their_version_vector_generation();
    test_updates_preserve_levels_and_entry_point();
    test_deleted_label_resurrection();
    test_update_capacity_rejection_is_atomic();
    test_save_load_and_post_load_update();
    topology_regression::test_update_batches_preserve_historical_topology();
    return 0;
}
