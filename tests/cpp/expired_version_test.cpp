// This test follows one history eviction from setup through query behavior
//
// 1. Build version 0 and advance one node's adjacency history through versions 1, 2 and 3
// 2. Confirm version 1 remains available after version 0 leaves the retained window
// 3. Confirm validation of the most recent graph succeeds and each query path reports version 0
//    as expired
// 4. Reload the graph in strict mode and confirm version 0 is rejected while version 1
//    remains available
//
// CMake fixes HNSW_MAX_VERSIONS=3 so the fixture evicts version 0 at the expected transition

#include "../../hnswlib/hnswlib.h"

#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <queue>
#include <vector>

// Prints each assertion result and exits immediately when a regression is found
static void require_true(bool expr, const char *message) {
    std::cout << (expr ? "PASS: " : "FAIL: ") << message << "\n";
    if (!expr) {
        std::exit(1);
    }
}

// Runs the most recent topology assertions, and prints SKIP instead of PASS when a build
// disables assertions
static void check_integrity(hnswlib::HierarchicalNSW<int> &index, const char *message) {
#ifdef NDEBUG
    std::cout << "SKIP: " << message << " because checkIntegrity assertions are disabled\n";
#else
    index.checkIntegrity();
    std::cout << "PASS: " << message << "\n";
#endif
}

// Returns vector_count made-up vectors of vector_dimension bytes each, stored one after another,
// so the test needs no dataset. It checks which versions a list still holds and what each query
// path reports, and no check depends on a distance.
// Byte byte_index of vector vector_index is (vector_index + 1) * (byte_index + 1) modulo 251.
// 251 is a prime larger than both factors, so no byte is 0. The vectors differ from each other
// (their first bytes are 1, 2, 3 and 4), and every run gets the same bytes.
static std::vector<unsigned char> make_test_vectors(size_t vector_count, size_t vector_dimension) {
    std::vector<unsigned char> points(vector_count * vector_dimension);
    for (size_t vector_index = 0; vector_index < vector_count; vector_index++) {
        for (size_t byte_index = 0; byte_index < vector_dimension; byte_index++) {
            const size_t value = ((vector_index + 1) * (byte_index + 1)) % 251;
            const size_t offset = vector_index * vector_dimension + byte_index;
            points[offset] = static_cast<unsigned char>(value);
        }
    }
    return points;
}

// A stop condition that never stops early and considers every candidate, so
// searchStopConditionClosest searches like the other APIs and the test checks only that it reports
// the expired version.
class TestStopCondition : public hnswlib::BaseSearchStopCondition<int> {
  public:
    // Keeps no results of its own, so the search's own result set is used
    void add_point_to_result(hnswlib::labeltype label, const void *datapoint, int dist) override {}
    // Keeps no results of its own, so there is nothing to remove
    void remove_point_from_result(hnswlib::labeltype label, const void *datapoint,
                                  int dist) override {}
    // Never stops early, so the search runs until its candidates run out
    bool should_stop_search(int candidate_dist, int lower_bound) override {
        return false;
    }
    // Considers every candidate
    bool should_consider_candidate(int candidate_dist, int lower_bound) override {
        return true;
    }
    // Never trims the result set
    bool should_remove_extra() override {
        return false;
    }
    // Keeps every result
    void filter_results(std::vector<std::pair<int, hnswlib::labeltype>> &candidates) override {}
};

// Gives one node a new adjacency state at the version, at level 0 and at every upper level of the
// node, without changing its vector or its neighbors. Each new state pushes the oldest retained one
// out of the node's history once the history is full.
static void advance_history(hnswlib::HierarchicalNSW<int> &index,
                            hnswlib::tableint history_internal_id, hnswlib::version_t version) {
    hnswlib::HierarchicalNSW<int>::PendingEviction pending = index.prepare_level0_eviction(
        history_internal_id, version, index.get_slot0_adj_list(history_internal_id),
        index.get_entry_adj_size(index.get_slot0(history_internal_id)));
    index.commit_eviction(pending);
    for (int level = 1; level <= index.element_levels_[history_internal_id]; level++) {
        index.add_upper_level_version(history_internal_id, level, version);
    }
}

// Runs the four steps of the comment at the top of this file.
int main() {
    const size_t vecdim = 128;
    const size_t initial_count = 4;
    const size_t M = 2;
    const size_t ef_construction = 10;

    std::vector<unsigned char> points = make_test_vectors(initial_count, vecdim);

    hnswlib::L2SpaceI l2space(vecdim);
    hnswlib::HierarchicalNSW<int> index(&l2space, initial_count, M, ef_construction);
    index.setEf(10);

    for (size_t i = 0; i < initial_count; i++) {
        index.addPoint((void *)(points.data() + i * vecdim), i, false, 0);
    }
    require_true(index.cur_element_count == initial_count, "initial points were inserted");

    hnswlib::tableint history_internal_id = initial_count;
    for (size_t i = 0; i < initial_count; i++) {
        if (index.element_levels_[i] > 0) {
            history_internal_id = i;
            break;
        }
    }
    require_true(history_internal_id < initial_count,
                 "test found an initial point with an upper layer");
    std::cout << "Advancing adjacency history for internal ID " << history_internal_id
              << " with upper level " << index.element_levels_[history_internal_id] << "\n";

    // Advance every adjacency level without changing the selected node's vector or topology
    advance_history(index, history_internal_id, 1);
    advance_history(index, history_internal_id, 2);
    advance_history(index, history_internal_id, 3);

    // Confirm version 1 remains available at both levels after version 0 leaves the retained window
    const bool version_1_is_retained =
        index.find_ring_buffer_entry(history_internal_id, 1) != nullptr &&
        index.find_ring_buffer_entry_higher(history_internal_id, 1, 1) != nullptr;
    require_true(version_1_is_retained,
                 "level 0 and upper level lookups can read retained version 1");

    // Confirm raw history lookup and the link list helpers agree that version 0 has expired
    const bool version_0_history_is_expired =
        index.find_ring_buffer_entry(history_internal_id, 0) == nullptr &&
        index.find_ring_buffer_entry_higher(history_internal_id, 1, 0) == nullptr;
    require_true(version_0_history_is_expired,
                 "level 0 and upper level history report version 0 as expired");

    const bool link_list_lookups_report_expiration =
        index.get_linklist0_version(history_internal_id, 0) == nullptr &&
        index.get_linklist_version(history_internal_id, 1, 0) == nullptr;
    require_true(link_list_lookups_report_expiration,
                 "level 0 and upper level link list lookups propagate expiration");
    require_true(index.minimum_valid_version_ == 1,
                 "discarded node history advances the strict version boundary");

    // Validate the most recent graph without asking the history lookups for the expired
    // version 0 state
    check_integrity(index, "checkIntegrity validates the current graph after version 0 expires");

    // searchBaseLayerST uses level-0 historical lookup and should report
    // expiration through QueryStatus.
    hnswlib::QueryStatus base_status = hnswlib::QueryStatus::Ok;
    auto base_result = index.searchBaseLayerST<true>(history_internal_id, points.data(), 10,
                                                     &base_status, nullptr, nullptr, 0);
    require_true(base_status == hnswlib::QueryStatus::ExpiredVersion && base_result.empty(),
                 "searchBaseLayerST returns empty result and ExpiredVersion status");

    // searchKnn should convert either upper-level or base-layer expiration into
    // the public QueryStatus value.
    hnswlib::QueryStatus search_status = hnswlib::QueryStatus::Ok;
    std::priority_queue<std::pair<int, hnswlib::labeltype>> search_result =
        index.searchKnn(points.data(), 1, &search_status, nullptr, 0);
    require_true(search_status == hnswlib::QueryStatus::ExpiredVersion && search_result.empty(),
                 "searchKnn returns empty result and ExpiredVersion status");

    hnswlib::QueryStatus closer_status = hnswlib::QueryStatus::Ok;
    std::vector<std::pair<int, hnswlib::labeltype>> closer_result =
        index.searchKnnCloserFirst(points.data(), 1, &closer_status, nullptr, 0);
    require_true(closer_status == hnswlib::QueryStatus::ExpiredVersion && closer_result.empty(),
                 "searchKnnCloserFirst returns empty result and ExpiredVersion status");

    TestStopCondition stop_condition;
    hnswlib::QueryStatus stop_status = hnswlib::QueryStatus::Ok;
    std::vector<std::pair<int, hnswlib::labeltype>> stop_result =
        index.searchStopConditionClosest(points.data(), stop_condition, &stop_status, nullptr, 0);
    require_true(stop_status == hnswlib::QueryStatus::ExpiredVersion && stop_result.empty(),
                 "searchStopConditionClosest returns empty result and ExpiredVersion status");

    // Reopen the same graph in strict mode so the earlier relaxed searches keep testing
    // traversal based expiration while this index tests strict rejection before traversal
    std::filesystem::path saved_index =
        std::filesystem::temp_directory_path() / "expired_version_strict_test.bin";
    index.saveIndex(saved_index.string());

    const bool nmslib_format = false;
    const size_t maximum_elements_from_file = 0;
    const bool allow_replace_deleted = false;
    const bool strict_snapshot_consistency = true;
    hnswlib::HierarchicalNSW<int> strict_index(&l2space, saved_index.string(), nmslib_format,
                                               maximum_elements_from_file, allow_replace_deleted,
                                               strict_snapshot_consistency);
    std::filesystem::remove(saved_index);

    // Strict consistency uses the same retained history loss to reject version 0
    // while version 1 remains available at query startup
    hnswlib::tableint strict_entry_point = 0;
    require_true(!strict_index.resolveQueryEntryPoint(0, strict_entry_point),
                 "strict consistency rejects version 0 at the entry point");
    require_true(strict_index.resolveQueryEntryPoint(1, strict_entry_point),
                 "strict consistency accepts retained version 1 at the entry point");

    return 0;
}
