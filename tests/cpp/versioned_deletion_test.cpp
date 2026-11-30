// Focused regressions for deletion
//
// This file contains seven independent cases
//
// 1. Marked live level 0 nodes retain logical adjacency sizes throughout history operations
// 2. Concurrent readers observe complete deletion publication
// 3. Every public query path includes a node before deletion and excludes it at and after deletion
// 4. A retired entry point remains a usable traversal anchor
// 5. Save and load preserve the retirement version
// 6. resizeIndex preserves existing retirement versions and initializes new capacity as active
// 7. Duplicate deletion, unmarking, resurrection through a new node, and deleted internal ID
//    replacement keep retirement final
// Cases 1, 5, 6, and 7 also validate stable newest stored topology through checkIntegrity

#include "../../hnswlib/hnswlib.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <limits>
#include <queue>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

using TestIndex = hnswlib::HierarchicalNSW<float>;
using NodeId = hnswlib::tableint;

// The marker sits at byte 2 of the packed live level 0 adjacency header, so
// this layout guarantees only ordinary unsigned char alignment
// atomic_ref requires its target to satisfy required_alignment, which a
// standard library may make stricter than alignof(unsigned char)
// Keep this as a compile time regression so an incompatible build fails before
// the test exercises potentially misaligned marker access
static_assert(std::atomic_ref<unsigned char>::required_alignment == alignof(unsigned char),
              "Packed delete marker requires ordinary unsigned char alignment");

// Prints each assertion result and exits immediately when a regression is found
static void require_true(bool expression, const char *message) {
    std::cout << (expression ? "PASS: " : "FAIL: ") << message << "\n";
    if (!expression) {
        std::exit(1);
    }
}

// Runs the most recent topology assertions, and prints SKIP instead of PASS when a build
// disables assertions
static void check_integrity(TestIndex &index, const char *message) {
#ifdef NDEBUG
    std::cout << "SKIP: " << message << " because checkIntegrity assertions are disabled\n";
#else
    index.checkIntegrity();
    std::cout << "PASS: " << message << "\n";
#endif
}

// Check the exact retirement version of a node
static bool has_delete_boundary(const TestIndex &index, NodeId internal_id,
                                hnswlib::version_t delete_version) {
    return index.isMarkedDeleted(internal_id, delete_version) &&
           (delete_version == 0 || !index.isMarkedDeleted(internal_id, delete_version - 1));
}

// Deletes the label at the version through the public call.
static void mark_delete_at_version(TestIndex &index, hnswlib::labeltype label,
                                   hnswlib::version_t version) {
    index.markDelete(label, version);
}

// True when IndexType has a markDelete that takes only a label. The static_assert below requires
// that it has none, so every deletion names its version.
template <typename IndexType, typename = void> struct HasUnversionedMarkDelete : std::false_type {};

template <typename IndexType>
struct HasUnversionedMarkDelete<IndexType,
                                std::void_t<decltype(std::declval<IndexType &>().markDelete(
                                    std::declval<hnswlib::labeltype>()))>> : std::true_type {};

static_assert(!HasUnversionedMarkDelete<TestIndex>::value,
              "markDelete must require an explicit deletion version");

// True when IndexType still has unmarkDelete. unmark_is_rejected uses it to accept both a removed
// and a rejecting unmarkDelete.
template <typename IndexType, typename = void> struct HasUnmarkDelete : std::false_type {};

template <typename IndexType>
struct HasUnmarkDelete<IndexType, std::void_t<decltype(std::declval<IndexType &>().unmarkDelete(
                                      std::declval<hnswlib::labeltype>()))>> : std::true_type {};

// Removing unmarkDelete or retaining it as a rejecting compatibility API both keep retirement final
template <typename IndexType>
static bool unmark_is_rejected(IndexType &index, hnswlib::labeltype label) {
    if constexpr (!HasUnmarkDelete<IndexType>::value) {
        return true;
    } else {
        try {
            index.unmarkDelete(label);
        } catch (const std::exception &) {
            return true;
        }
        return false;
    }
}

// Returns true when a searchKnn result holds the label. The queue is a copy, so it can be emptied.
static bool queue_contains_label(std::priority_queue<std::pair<float, hnswlib::labeltype>> results,
                                 hnswlib::labeltype expected_label) {
    while (!results.empty()) {
        if (results.top().second == expected_label) {
            return true;
        }
        results.pop();
    }
    return false;
}

// Returns true when a result list holds the label.
static bool vector_contains_label(const std::vector<std::pair<float, hnswlib::labeltype>> &results,
                                  hnswlib::labeltype expected_label) {
    for (const auto &result : results) {
        if (result.second == expected_label) {
            return true;
        }
    }
    return false;
}

// Install a deterministic live adjacency without depending on graph construction heuristics
static void write_live_adjacency(TestIndex &index, NodeId internal_id,
                                 const std::vector<NodeId> &adjacency) {
    require_true(adjacency.size() <= index.maxM0_,
                 "the fixture adjacency fits the live level 0 allocation");
    index.set_slot0_adj_size(internal_id, static_cast<hnswlib::linklistsizeint>(adjacency.size()));
    std::copy(adjacency.begin(), adjacency.end(), index.get_slot0_adj_list(internal_id));
}

// Copy a reconstructed entry only after confirming its logical count fits level 0 storage
static std::vector<NodeId> copy_entry_adjacency(TestIndex &index, char *entry) {
    require_true(entry != nullptr, "the requested historical entry exists");
    const hnswlib::linklistsizeint count = index.get_entry_adj_size(entry);
    require_true(count <= index.maxM0_,
                 "the reconstructed adjacency count fits the level 0 allocation");
    NodeId *adjacency = index.get_entry_adj_list(entry);
    return std::vector<NodeId>(adjacency, adjacency + count);
}

// Build the same four node fixture and install internal node 0's live level 0 adjacency for each
// history case
class Level0DeletionFixture {
  public:
    hnswlib::L2Space space;
    std::array<float, 4> points;
    TestIndex index;

    // Inserts points 0 to 3 at version 0, all on level 0, and gives node 0 the neighbors 1, 2, 3.
    Level0DeletionFixture()
        : space(1), points{{0.0f, 1.0f, 2.0f, 3.0f}}, index(&space, points.size(), 2, 10, 100) {
        index.mult_ = 0.0;
        for (size_t i = 0; i < points.size(); i++) {
            index.addPoint(&points[i], i, false, 0);
        }
        write_live_adjacency(index, 0, {1, 2, 3});
    }
};

// Retain every reachable candidate so the test checks deletion visibility rather than a
// stopping heuristic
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
//   Node 0 has the three logical neighbors [1, 2, 3]
//   Its live level 0 header also contains the delete marker in a flag byte within the packed header
//   Historical reconstruction and transition preparation must read logical count 3
//   without treating the flag as count data
static void test_marked_level0_history_uses_logical_degree() {
    {
        // Prepare node 0's adjacency state tagged with version ID 0 for archival
        // while the live header is unmarked
        Level0DeletionFixture fixture;
        TestIndex &index = fixture.index;

        TestIndex::PendingEviction pending =
            index.prepare_level0_eviction(0, 1, index.get_slot0_adj_list(0), 3);
        require_true(pending.valid && pending.old_size == 3,
                     "the unmarked live adjacency is copied with logical count 3");
        index.commit_eviction(pending);
        index.markDelete(0, 1);

        // Reconstruct the adjacency state tagged with version ID 0 from a marked live
        // starting point
        const std::vector<NodeId> reconstructed =
            copy_entry_adjacency(index, index.find_ring_buffer_entry(0, 0));
        require_true(reconstructed == std::vector<NodeId>({1, 2, 3}),
                     "marked live reconstruction copies only the logical neighbors");
        // Reading history must not clear or otherwise modify the live marker
        require_true(index.isMarkedDeleted(0),
                     "historical reconstruction preserves the delete marker");
        check_integrity(
            index, "checkIntegrity validates topology after deletion follows history archival");
    }

    {
        // Mark the live slot before preparing its adjacency state for archival
        Level0DeletionFixture fixture;
        TestIndex &index = fixture.index;
        index.markDelete(0, 0);

        // The temporary copy must contain three internal IDs rather than the full packed
        // header value
        const std::vector<NodeId> incoming{3, 2, 1};
        TestIndex::PendingEviction pending =
            index.prepare_level0_eviction(0, 1, incoming.data(), incoming.size());
        require_true(pending.valid && pending.old_size == 3,
                     "marked live adjacency preparation reads logical count 3");
        require_true(std::vector<NodeId>(pending.old_adj, pending.old_adj + pending.old_size) ==
                         std::vector<NodeId>({1, 2, 3}),
                     "marked live adjacency preparation copies the expected neighbor IDs");

        // Write the adjacency state tagged with version ID 1, then archive the prepared
        // reverse delta
        write_live_adjacency(index, 0, incoming);
        index.commit_eviction(pending);

        // The newest stored adjacency state must retain its logical count and retirement version
        require_true(index.get_entry_adj_size(index.get_slot0(0)) == 3,
                     "the newest stored adjacency state reports logical count 3");
        require_true(has_delete_boundary(index, 0, 0),
                     "advancing the adjacency state preserves delete version 0");
        // The archived reverse delta must reconstruct the preceding adjacency state
        const std::vector<NodeId> reconstructed =
            copy_entry_adjacency(index, index.find_ring_buffer_entry(0, 0));
        require_true(reconstructed == std::vector<NodeId>({1, 2, 3}),
                     "the archived reverse delta reconstructs the preceding adjacency state");
        check_integrity(index,
                        "checkIntegrity validates topology after history advances a deleted node");
    }
}

// Example:
//   One thread retires a node with a distinctive near maximum retirement version
//   A second thread reads while the writer runs and makes one stable observation afterward
//   Every observed marker must expose the exact retirement version and nonzero checked
//   search bookkeeping
static void test_marker_publication_during_concurrent_reads() {
    // Finish constructing the one node fixture before either worker starts
    hnswlib::L2Space space(1);
    TestIndex index(&space, 1, 2, 10, 100);
    index.mult_ = 0.0;

    float point = 0.0f;
    index.addPoint(&point, 100, false, 0);
    const hnswlib::version_t delete_version = std::numeric_limits<hnswlib::version_t>::max() - 37;

    // Coordinate the worker lifetime without ordering the marker read after its publication
    std::atomic<bool> start{false};
    std::atomic<bool> writer_finished{false};
    bool reader_saw_published_marker = false;
    bool reader_saw_invalid_boundary = false;
    bool reader_saw_unarmed_search = false;

    std::thread reader([&] {
        // Wait until the writer is about to begin publishing the retirement
        while (!start.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }

        // An acquire read that observes the marker is the publication point
        // after which the retirement version is meaningful
        do {
            if (index.isMarkedDeleted(0)) {
                reader_saw_published_marker = true;
                reader_saw_invalid_boundary =
                    !has_delete_boundary(index, 0, delete_version) || reader_saw_invalid_boundary;
                reader_saw_unarmed_search =
                    index.getDeletedCount() == 0 || reader_saw_unarmed_search;
            }
        } while (!writer_finished.load(std::memory_order_acquire));

        // Make one stable observation after the writer has completed
        if (index.isMarkedDeleted(0)) {
            reader_saw_published_marker = true;
            reader_saw_invalid_boundary =
                !has_delete_boundary(index, 0, delete_version) || reader_saw_invalid_boundary;
            reader_saw_unarmed_search = index.getDeletedCount() == 0 || reader_saw_unarmed_search;
        }
    });

    std::thread writer([&] {
        // Publish the retirement version and checked search bookkeeping before the release
        // marker update
        start.store(true, std::memory_order_release);
        index.markDelete(100, delete_version);
        writer_finished.store(true, std::memory_order_release);
    });

    reader.join();
    writer.join();

    // Validate the reader's marker observations and the final stable index state
    require_true(reader_saw_published_marker, "the reader observes the published delete marker");
    require_true(!reader_saw_invalid_boundary,
                 "every observed marker exposes the exact delete version");
    require_true(!reader_saw_unarmed_search,
                 "every observed marker has nonzero checked search bookkeeping");
    require_true(has_delete_boundary(index, 0, delete_version),
                 "publication applies the requested delete version");
    require_true(index.getDeletedCount() == 1,
                 "one terminal deletion increments the deleted count once");
}

// Example:
//   Label 100 is inserted with version ID 0 and retired with retirement version 1
//   It can enter results at version ID 0 but is excluded at version IDs 1 and 2
//   The three result query APIs exercised below apply the same retirement version
static void test_query_visibility_boundary() {
    // Build a small deterministic graph with one node to delete and one node that stays active
    hnswlib::L2Space space(1);
    TestIndex index(&space, 8, 2, 10, 100);
    index.setEf(8);

    float points[] = {0.0f, 10.0f};
    const hnswlib::labeltype deleted_label = 100;
    const hnswlib::labeltype active_label = 200;

    // Keep node 0 as a deterministic level 1 entry point and give it one active neighbor
    index.addPoint(&points[0], deleted_label, 1, 0);
    index.addPoint(&points[1], active_label, 1, 0);

    // Retire it with retirement version 1 and confirm it is counted once
    mark_delete_at_version(index, deleted_label, 1);
    require_true(index.getDeletedCount() == 1, "one terminal deletion is counted");

    // A search at version ID 0 must still return the node
    hnswlib::QueryStatus version_0_status = hnswlib::QueryStatus::ExpiredVersion;
    std::priority_queue<std::pair<float, hnswlib::labeltype>> version_0_results =
        index.searchKnn(&points[0], 2, &version_0_status, nullptr, 0);
    require_true(version_0_status == hnswlib::QueryStatus::Ok,
                 "searchKnn completes for requested version ID 0");
    require_true(queue_contains_label(version_0_results, deleted_label),
                 "searchKnn returns the node before its delete version");

    // A search at the retirement version must exclude the deleted node but retain active results
    hnswlib::QueryStatus version_1_status = hnswlib::QueryStatus::ExpiredVersion;
    std::priority_queue<std::pair<float, hnswlib::labeltype>> version_1_results =
        index.searchKnn(&points[0], 2, &version_1_status, nullptr, 1);
    require_true(version_1_status == hnswlib::QueryStatus::Ok,
                 "searchKnn completes at the delete version");
    require_true(!queue_contains_label(version_1_results, deleted_label),
                 "searchKnn excludes the node at its delete version");
    require_true(queue_contains_label(version_1_results, active_label),
                 "searchKnn still returns an active neighbor at the delete version");

    // A search after the retirement version must continue to exclude the retired node
    hnswlib::QueryStatus version_2_status = hnswlib::QueryStatus::ExpiredVersion;
    std::priority_queue<std::pair<float, hnswlib::labeltype>> version_2_results =
        index.searchKnn(&points[0], 2, &version_2_status, nullptr, 2);
    require_true(version_2_status == hnswlib::QueryStatus::Ok &&
                     !queue_contains_label(version_2_results, deleted_label),
                 "searchKnn excludes the node after its delete version");

    // Apply the same checks before and at the retirement version to the closer first query path
    hnswlib::QueryStatus closer_version_0_status = hnswlib::QueryStatus::ExpiredVersion;
    std::vector<std::pair<float, hnswlib::labeltype>> closer_version_0_results =
        index.searchKnnCloserFirst(&points[0], 2, &closer_version_0_status, nullptr, 0);
    require_true(closer_version_0_status == hnswlib::QueryStatus::Ok &&
                     vector_contains_label(closer_version_0_results, deleted_label),
                 "searchKnnCloserFirst returns the node before its delete version");

    hnswlib::QueryStatus closer_version_1_status = hnswlib::QueryStatus::ExpiredVersion;
    std::vector<std::pair<float, hnswlib::labeltype>> closer_version_1_results =
        index.searchKnnCloserFirst(&points[0], 2, &closer_version_1_status, nullptr, 1);
    require_true(closer_version_1_status == hnswlib::QueryStatus::Ok &&
                     !vector_contains_label(closer_version_1_results, deleted_label),
                 "searchKnnCloserFirst excludes the node at its delete version");

    // Apply the same retirement version checks when a custom stop condition controls
    // result collection
    AllowAllStopCondition version_0_stop_condition;
    hnswlib::QueryStatus stop_version_0_status = hnswlib::QueryStatus::ExpiredVersion;
    std::vector<std::pair<float, hnswlib::labeltype>> stop_version_0_results =
        index.searchStopConditionClosest(&points[0], version_0_stop_condition,
                                         &stop_version_0_status, nullptr, 0);
    require_true(stop_version_0_status == hnswlib::QueryStatus::Ok &&
                     vector_contains_label(stop_version_0_results, deleted_label),
                 "searchStopConditionClosest returns the node before its delete version");

    AllowAllStopCondition version_1_stop_condition;
    hnswlib::QueryStatus stop_version_1_status = hnswlib::QueryStatus::ExpiredVersion;
    std::vector<std::pair<float, hnswlib::labeltype>> stop_version_1_results =
        index.searchStopConditionClosest(&points[0], version_1_stop_condition,
                                         &stop_version_1_status, nullptr, 1);
    require_true(stop_version_1_status == hnswlib::QueryStatus::Ok &&
                     !vector_contains_label(stop_version_1_results, deleted_label),
                 "searchStopConditionClosest excludes the node at its delete version");
}

// Example:
//   Internal node 0 is the most recent entry point and is retired at version ID 1
//   It remains in the graph as a traversal anchor for active nodes
//   It is also still a valid result for a queried version ID before its retirement
static void test_deleted_entry_point_remains_traversable() {
    // Give node 0 a higher level so it is the deterministic entry point for this graph
    hnswlib::L2Space space(1);
    TestIndex index(&space, 8, 2, 10, 100);
    index.setEf(8);

    float points[] = {0.0f, 10.0f};
    const hnswlib::labeltype entry_point_label = 100;
    const hnswlib::labeltype active_label = 200;

    index.addPoint(&points[0], entry_point_label, 2, 0);
    index.addPoint(&points[1], active_label, 1, 0);
    require_true(index.enterpoint_node_ == 0,
                 "the fixture's most recent entry point uses internal ID 0");

    // Deletion changes result visibility without rewriting the graph's routing anchor
    mark_delete_at_version(index, entry_point_label, 1);
    require_true(index.enterpoint_node_ == 0,
                 "terminal deletion doesn't replace the most recent entry point");

    // A search at version ID 1 must traverse the deleted entry point and return its active neighbor
    hnswlib::QueryStatus current_status = hnswlib::QueryStatus::ExpiredVersion;
    std::priority_queue<std::pair<float, hnswlib::labeltype>> current_results =
        index.searchKnn(&points[1], 1, &current_status, nullptr, 1);
    require_true(current_status == hnswlib::QueryStatus::Ok && !current_results.empty() &&
                     current_results.top().second == active_label,
                 "search traverses a deleted entry point to return an active node");

    // A search at version ID 0 must still be allowed to return the entry point itself
    hnswlib::QueryStatus historical_status = hnswlib::QueryStatus::ExpiredVersion;
    std::priority_queue<std::pair<float, hnswlib::labeltype>> historical_results =
        index.searchKnn(&points[0], 1, &historical_status, nullptr, 0);
    require_true(historical_status == hnswlib::QueryStatus::Ok && !historical_results.empty() &&
                     historical_results.top().second == entry_point_label,
                 "the same entry point remains returnable before its delete version");
}

// Example:
//   Save an index after label 100 becomes deleted at version ID 1
//   Load it into a fresh index and query before and at the retirement version
//   The fresh load must preserve result eligibility before the retirement version,
//   exclusion at the retirement version, and the deleted count
static void test_save_and_load_preserve_deletion_version() {
    const std::filesystem::path saved_index =
        std::filesystem::temp_directory_path() / "versioned_deletion_test.bin";
    hnswlib::L2Space space(1);

    float points[] = {0.0f, 10.0f};
    const hnswlib::labeltype deleted_label = 100;
    const hnswlib::labeltype active_label = 200;

    // Create and save an index whose deletion metadata has retirement version 1
    TestIndex index(&space, 8, 2, 10, 100);
    index.setEf(8);
    index.addPoint(&points[0], deleted_label, 1, 0);
    index.addPoint(&points[1], active_label, 1, 0);
    mark_delete_at_version(index, deleted_label, 1);
    index.saveIndex(saved_index.string());

    // Load the saved state into a fresh index before removing the temporary file
    TestIndex loaded(&space, saved_index.string(), false, 8, false);
    loaded.setEf(8);
    std::filesystem::remove(saved_index);

    require_true(loaded.getDeletedCount() == 1, "load restores the current deleted count");

    // A search at version ID 0 must still return the node after loading
    hnswlib::QueryStatus historical_status = hnswlib::QueryStatus::ExpiredVersion;
    std::priority_queue<std::pair<float, hnswlib::labeltype>> historical_results =
        loaded.searchKnn(&points[0], 2, &historical_status, nullptr, 0);
    require_true(historical_status == hnswlib::QueryStatus::Ok &&
                     queue_contains_label(historical_results, deleted_label),
                 "load preserves visibility before the delete version");

    // A search at the loaded retirement version must still exclude the node
    hnswlib::QueryStatus current_status = hnswlib::QueryStatus::ExpiredVersion;
    std::priority_queue<std::pair<float, hnswlib::labeltype>> current_results =
        loaded.searchKnn(&points[0], 2, &current_status, nullptr, 1);
    require_true(current_status == hnswlib::QueryStatus::Ok &&
                     !queue_contains_label(current_results, deleted_label),
                 "load preserves exclusion at the delete version");
    check_integrity(loaded, "checkIntegrity validates deletion topology after persistence");
}

// Example:
//   Delete label 100 at version ID 1, then grow the index and add label 300 in the new capacity
//   Resizing preserves the old retirement version, then node creation initializes the newly used
//   slot as active
//   Both the existing active label and the newly inserted label remain eligible for results
static void test_resize_preserves_deletion_version() {
    // Fill the original capacity with one node to delete and one node that remains active
    hnswlib::L2Space space(1);
    TestIndex index(&space, 2, 2, 10, 100);
    index.setEf(8);

    float points[] = {0.0f, 10.0f, 20.0f};
    const hnswlib::labeltype deleted_label = 100;
    const hnswlib::labeltype existing_active_label = 200;
    const hnswlib::labeltype new_capacity_label = 300;

    index.addPoint(&points[0], deleted_label, 1, 0);
    index.addPoint(&points[1], existing_active_label, 1, 0);
    mark_delete_at_version(index, deleted_label, 1);

    // Grow the capacity, then create a physical node in a newly available slot at version ID 1
    index.resizeIndex(4);
    index.addPoint(&points[2], new_capacity_label, 1, 1);

    // Resizing must preserve visibility from before the existing node's retirement version
    hnswlib::QueryStatus historical_status = hnswlib::QueryStatus::ExpiredVersion;
    std::priority_queue<std::pair<float, hnswlib::labeltype>> historical_results =
        index.searchKnn(&points[0], 3, &historical_status, nullptr, 0);
    require_true(historical_status == hnswlib::QueryStatus::Ok &&
                     queue_contains_label(historical_results, deleted_label),
                 "resize preserves visibility before the existing delete version");

    // At queried version ID 1 only the retired node is excluded from results
    hnswlib::QueryStatus current_status = hnswlib::QueryStatus::ExpiredVersion;
    std::priority_queue<std::pair<float, hnswlib::labeltype>> current_results =
        index.searchKnn(&points[2], 3, &current_status, nullptr, 1);
    const bool current_visibility_is_correct =
        current_status == hnswlib::QueryStatus::Ok &&
        !queue_contains_label(current_results, deleted_label) &&
        queue_contains_label(current_results, existing_active_label) &&
        queue_contains_label(current_results, new_capacity_label);
    require_true(
        current_visibility_is_correct,
        "resize preserves the deletion while node creation initializes the new slot as active");
    check_integrity(index, "checkIntegrity validates topology after resize and insertion");
}

// Example:
//   A physical node receives one retirement version
//   A later delete can't replace that version and unmarking can't remove it
//   Re-adding its external label appends a new physical node without changing the deleted node
//   Replacement disabled mode can't reuse its internal ID for a different external label
static void test_terminal_lifecycle() {
    hnswlib::L2Space space(1);
    float points[] = {0.0f, 10.0f};
    const hnswlib::labeltype deleted_label = 100;

    // Establish the node's retirement version as 1
    TestIndex index(&space, 4, 2, 10, 100);
    index.addPoint(&points[0], deleted_label, 1, 0);
    mark_delete_at_version(index, deleted_label, 1);

    // A second delete must not replace the original retirement version
    bool duplicate_delete_was_rejected = false;
    try {
        mark_delete_at_version(index, deleted_label, 2);
    } catch (const std::exception &) {
        duplicate_delete_was_rejected = true;
    }
    require_true(duplicate_delete_was_rejected,
                 "a second deletion can't replace the original delete version");
    // Rejection must preserve the deleted count and the original retirement version
    require_true(index.getDeletedCount() == 1,
                 "a rejected duplicate deletion doesn't change the deleted count");
    require_true(has_delete_boundary(index, 0, 1),
                 "a rejected duplicate deletion doesn't replace the original delete version");

    // Retirement can't be reversed through the legacy unmark operation
    require_true(unmark_is_rejected(index, deleted_label),
                 "unmarking is absent or rejected under terminal deletion");
    require_true(has_delete_boundary(index, 0, 1),
                 "a rejected public unmark preserves the delete version");
    require_true(index.getDeletedCount() == 1,
                 "a rejected public unmark preserves the deleted count");

    // Direct internal ID unmarking must reject before clearing any retirement state
    bool internal_unmark_was_rejected = false;
    try {
        index.unmarkDeletedInternal(0);
    } catch (const std::runtime_error &) {
        internal_unmark_was_rejected = true;
    }
    require_true(internal_unmark_was_rejected,
                 "direct internal unmarking is rejected under terminal deletion");

    // The rejected internal helper must preserve the marker, retirement version, and deleted count
    require_true(index.isMarkedDeleted(0),
                 "a rejected internal unmark leaves the delete marker set");
    require_true(has_delete_boundary(index, 0, 1),
                 "a rejected internal unmark preserves the delete version");
    require_true(index.getDeletedCount() == 1,
                 "a rejected internal unmark preserves the deleted count");

    // Re-adding the external label appends a new physical node without unmarking the deleted
    // physical node
    index.addPoint(&points[1], deleted_label, false, 2);
    const NodeId resurrected_id = index.label_lookup_.at(deleted_label);
    require_true(resurrected_id == 1 && index.getCurrentElementCount() == 2 &&
                     index.getDeletedCount() == 1,
                 "deleted-label resurrection appends one fresh physical generation");
    require_true(
        index.isMarkedDeleted(0) && has_delete_boundary(index, 0, 1) &&
            !index.isMarkedDeleted(resurrected_id) && index.getExternalLabel(0) == deleted_label &&
            index.getExternalLabel(resurrected_id) == deleted_label,
        "resurrection preserves the deleted generation and publishes an active fresh generation");
    check_integrity(index, "checkIntegrity validates deleted-label resurrection topology");

    // Replacement disabled mode must reject the inherited slot reuse request
    TestIndex replacement_index(&space, 4, 2, 10, 100);
    replacement_index.addPoint(&points[0], deleted_label, 1, 0);
    mark_delete_at_version(replacement_index, deleted_label, 1);
    bool deleted_id_replacement_was_rejected = false;
    try {
        replacement_index.addPoint(&points[1], 200, true, 1);
    } catch (const std::runtime_error &) {
        deleted_id_replacement_was_rejected = true;
    }
    require_true(deleted_id_replacement_was_rejected,
                 "replacement disabled mode rejects reuse of a terminally deleted physical node's "
                 "internal ID");
    require_true(
        replacement_index.getCurrentElementCount() == 1 &&
            replacement_index.getDeletedCount() == 1 &&
            replacement_index.label_lookup_.size() == 1 &&
            replacement_index.label_lookup_.at(deleted_label) == 0 &&
            replacement_index.label_lookup_.count(200) == 0 &&
            replacement_index.getExternalLabel(0) == deleted_label &&
            replacement_index.isMarkedDeleted(0) && has_delete_boundary(replacement_index, 0, 1),
        "rejected replacement preserves counts, mapping, marker, label, and delete boundary");
}

// Runs the seven cases of the comment at the top of this file.
int main() {
    // Run each test case so the assertion output shows which behavior failed
    test_marked_level0_history_uses_logical_degree();
    test_marker_publication_during_concurrent_reads();
    test_query_visibility_boundary();
    test_deleted_entry_point_remains_traversable();
    test_save_and_load_preserve_deletion_version();
    test_resize_preserves_deletion_version();
    test_terminal_lifecycle();
    return 0;
}
