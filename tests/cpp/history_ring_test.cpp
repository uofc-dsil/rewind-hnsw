// Focused regressions for bounded adjacency history
//
// This test follows one graph through the same transitions at level 0 and level 1
//
// 1. A second change within one version on a new node leaves history unallocated
// 2. Allocated empty lists remain empty through repair, save and load
// 3. Repeated appends fill history and evict oldest records with sparse version IDs
// 4. Repairing a delta within one version preserves all earlier ordered adjacency and
//    history metadata
// 5. Save and load preserve empty, partial and full lists before another append
// The fixture also checks expiration boundaries and capacity independent metadata size at
// each configured capacity
// Capacities above 400 also run a long retained history check on one node
// Direct helper publication isolates history behavior from graph maintenance
// The manually edited outgoing lists aren't a checkIntegrity or recall fixture
//
// CMake builds this fixture at HNSW_MAX_VERSIONS values 1, 2, 3, 4, 100, 255, 256, 300 and 512
// These cover disabled history, bounded retention and repeated eviction without an external dataset
// Each executable takes a directory for saved indexes and removes those files after a
// successful reload
// Build: make -C build history_ring_tests -j2
// Run: (cd build && ctest -R '^history_ring_test_' --output-on-failure)

#include <hnswlib/hnswlib.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using Index = hnswlib::HierarchicalNSW<float>;
using Adjacency = std::vector<hnswlib::tableint>;

static_assert(HISTORY_TEST_MAX_VERSIONS >= 1 && HISTORY_TEST_MAX_VERSIONS <= 512,
              "HISTORY_TEST_MAX_VERSIONS must be between 1 and 512");
static_assert(Index::MAX_VERSIONS == HISTORY_TEST_MAX_VERSIONS,
              "The test must use the requested history capacity");

// An independent expected adjacency state, including versions skipped by later appends
struct Snapshot {
    hnswlib::version_t version;
    Adjacency adjacency;
};

// What a node's packed history holds at one level: its record count and the version of each
// record, newest first.
struct HistoryState {
    size_t count;
    std::vector<hnswlib::version_t> versions;

    // Two states are equal when the counts and the version lists are equal.
    bool operator==(const HistoryState &) const = default;
};

// Throws std::runtime_error with the message when the condition is false. main catches it
// and fails.
static void require(bool condition, const std::string &message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

// Returns node 0's packed history at the level, or nullptr when it has none.
static Index::HistoricalList *historical_list(Index &index, int level) {
    if (level == 0) {
        return index.get_historical_list(0);
    }
    return index.get_upper_historical_list(0, level);
}

// Follow every owned record, checking count and order without relying on query reconstruction
static HistoryState history_state(Index &index, int level) {
    const Index::HistoricalList *history = historical_list(index, level);
    HistoryState state{level == 0 ? index.get_historical_count(0)
                                  : index.get_upper_historical_count(0, level),
                       {}};
    for (size_t i = 0; history != nullptr && i < history->count; ++i) {
        char *record = index.history_record(history, i);
        require(state.versions.size() < state.count,
                "history contains a cycle or more records than its count");
        const hnswlib::version_t version = index.get_entry_version(record);
        require(state.versions.empty() || version < state.versions.back(),
                "historical records aren't ordered from most recent to oldest");
        state.versions.push_back(version);
    }
    require(state.versions.size() == state.count, "linked record count differs from metadata");
    return state;
}

// Publish explicit adjacency without invoking graph repair or creating history
static void publish(Index &index, int level, const Adjacency &adjacency) {
    char *slot0 = level == 0 ? index.get_slot0(0) : index.get_upper_slot0(0, level);
    if (!adjacency.empty()) {
        std::memcpy(index.get_entry_adj_list(slot0), adjacency.data(),
                    adjacency.size() * sizeof(hnswlib::tableint));
    }
    if (level == 0) {
        index.set_slot0_adj_size(0, adjacency.size());
    } else {
        index.set_upper_slot0_adj_size(0, level, adjacency.size());
    }
}

// Vary ordered contents and list lengths deterministically, including empty adjacency
static Adjacency next_adjacency(size_t step, int level, bool repair) {
    // A repair shifts both the length and the neighbors, so it differs from its step's append
    size_t length_shift = 0;
    size_t neighbor_shift = 0;
    if (repair) {
        length_shift = 3;
        neighbor_shift = 5;
    }
    // Keeps the length within the list's room: 2 * M = 32 neighbors at level 0, M = 16 above
    size_t length_limit = 17;
    if (level == 0) {
        length_limit = 33;
    }
    Adjacency adjacency;
    const size_t length = (step + size_t(level) + length_shift) % length_limit;
    for (size_t position = 0; position < length; ++position) {
        adjacency.push_back(1 +
                            (step * 11 + size_t(level) * 3 + position * 7 + neighbor_shift) % 63);
    }
    return adjacency;
}

// Compare the stored list directly so ANN search success can't hide a broken reverse delta chain
static void check_adjacency(Index &index, int level, hnswlib::version_t requested,
                            const Snapshot &expected, size_t &comparisons) {
    char *entry = level == 0 ? index.find_ring_buffer_entry(0, requested)
                             : index.find_ring_buffer_entry_higher(0, level, requested);
    const std::string context =
        "level " + std::to_string(level) + " requested version " + std::to_string(requested);
    require(entry != nullptr, context + " is unexpectedly unavailable");
    require(index.get_entry_version(entry) == expected.version,
            context + " selects the wrong local state");
    const hnswlib::tableint *begin = index.get_entry_adj_list(entry);
    const Adjacency actual(begin, begin + index.get_entry_adj_size(entry));
    require(actual == expected.adjacency, context + " reconstructs the wrong ordered adjacency");
    ++comparisons;
}

// Verify retained states, gaps between version IDs and the first expired version against the
// fixture model
static void check_history(Index &index, int level, const std::vector<Snapshot> &snapshots,
                          size_t &comparisons) {
    const size_t completed = snapshots.size() - 1;
    const size_t retained = std::min(completed, size_t(Index::HISTORICAL_SLOTS));
    const size_t oldest = completed - retained;
    const HistoryState state = history_state(index, level);
    require(state.count == retained, "committed history count differs from retained states");
    const bool full =
        level == 0 ? index.is_historical_full(0) : index.is_upper_historical_full(0, level);
    require(full == (retained == Index::HISTORICAL_SLOTS),
            "fullness doesn't match retained history");

    for (size_t position = oldest; position <= completed; ++position) {
        check_adjacency(index, level, snapshots[position].version, snapshots[position],
                        comparisons);
        const hnswlib::version_t gap = position < completed ? snapshots[position + 1].version - 1
                                                            : snapshots[position].version + 1;
        check_adjacency(index, level, gap, snapshots[position], comparisons);
    }
    if (oldest > 0) {
        require(index.get_linklist_at_level_version(0, level, snapshots[oldest].version - 1) ==
                    nullptr,
                "an evicted local state is still reported as available");
    }

    // The stored chain must contain exactly the retained versions, with no metadata when history
    // is disabled
    Index::HistoricalList *history = historical_list(index, level);
    require(retained == 0 || history != nullptr,
            "retained history is missing its metadata allocation");
    require(Index::HISTORICAL_SLOTS > 0 || history == nullptr,
            "disabled history allocated a metadata block");
    for (size_t position = 0; position < retained; ++position) {
        require(state.versions[position] == snapshots[completed - 1 - position].version,
                "linked history retained the wrong version sequence");
    }
}

// Compact metadata stores counts and capacities without a configured-size inline array
static void check_layout(Index &index) {
    static_assert(sizeof(hnswlib::adjlist_slot_t) == 2,
                  "historical record count must remain two bytes");
    static_assert(sizeof(Index::HistoricalList) <= 24,
                  "history metadata mustn't contain a capacity sized pointer array");
    const size_t header = sizeof(hnswlib::version_t) + sizeof(hnswlib::linklistsizeint);
    const size_t level0 = header + index.maxM0_ * sizeof(hnswlib::tableint) + sizeof(float) +
                          sizeof(hnswlib::labeltype) + sizeof(char *) + sizeof(hnswlib::version_t);
    const size_t upper = header + index.maxM_ * sizeof(hnswlib::tableint) + sizeof(char *);
    require(index.size_data_per_element_ == level0, "inline level 0 node layout grew");
    require(index.size_links_per_element_ == upper, "inline upper level layout grew");
}

// Report a shared workload prefix so high capacity builds can compare live history allocations
static void report_common_allocation(Index &index,
                                     const std::array<std::vector<Snapshot>, 2> &snapshots) {
    size_t records = 0;
    size_t requested = 0;
    size_t payload = 0;
    size_t expected_payload = 0;
    for (int level = 0; level < 2; ++level) {
        const auto *history = historical_list(index, level);
        requested += index.history_requested_bytes(history);
        for (size_t i = 0; history != nullptr && i < history->count; ++i) {
            ++records;
            payload += index.delta_slot_size(index.history_record(history, i));
        }
        const size_t completed = snapshots[level].size() - 1;
        const size_t retained = std::min(completed, size_t(Index::HISTORICAL_SLOTS));
        for (size_t i = completed - retained; i < completed; ++i) {
            const Adjacency &older = snapshots[level][i].adjacency;
            const Adjacency &newer = snapshots[level][i + 1].adjacency;
            // A delta records one operation per older position that the newer list lacks or changes
            size_t operations = 0;
            for (size_t j = 0; j < older.size(); ++j) {
                if (j >= newer.size() || older[j] != newer[j]) {
                    operations += 1;
                }
            }
            expected_payload += sizeof(hnswlib::version_t) + sizeof(hnswlib::linklistsizeint) +
                                sizeof(uint8_t) +
                                operations * (sizeof(uint8_t) + sizeof(hnswlib::tableint));
        }
    }
    require(payload == expected_payload,
            "encoded payload sizes differ from independent state changes");
    std::cout << "COMMON_ALLOCATION: completed_appends=8 records=" << records
              << " per_history_requested_bytes=" << requested << " payload_bytes=" << payload
              << '\n';
}

// Check a saved and reloaded copy, then swap it in, and later steps write through
// the reloaded empty, partial and full lists
static void reload_index(std::unique_ptr<Index> &index, hnswlib::L2Space &space,
                         const std::filesystem::path &directory,
                         const std::array<std::vector<Snapshot>, 2> &snapshots,
                         size_t &comparisons) {
    const std::filesystem::path path = directory / "round-trip.bin";
    index->saveIndex(path.string());
    require(std::filesystem::file_size(path) == index->indexFileSize(),
            "serialized size estimate differs from actual file size");
    std::unique_ptr<Index> loaded =
        std::make_unique<Index>(&space, path.string(), false, 0, false, false);
    check_layout(*loaded);
    require(loaded->minimum_valid_version_.load() == index->minimum_valid_version_.load(),
            "reload changed the minimum valid version");
    for (int level = 0; level < 2; ++level) {
        require(history_state(*loaded, level) == history_state(*index, level),
                "reload changed history metadata");
        require((historical_list(*loaded, level) != nullptr) ==
                    (historical_list(*index, level) != nullptr),
                "reload changed whether the history metadata is allocated");
        check_history(*loaded, level, snapshots[level], comparisons);
    }
    index.swap(loaded);
    std::filesystem::remove(path);
}

#if HISTORY_TEST_MAX_VERSIONS > 400
// Long retained history check
//
// 1. Insert node 0 at the origin, then one point per version on its own axis, each closer to the
//    origin than every earlier point. Node 0 is every point's nearest neighbor and keeps the
//    newest points, so its level 0 adjacency changes in every version
// 2. Record node 0's ordered level 0 adjacency after each version
// 3. Confirm node 0 retains one record per earlier version, nothing expires and every
//    version reconstructs
// 4. Confirm a search from the origin at every version returns the brute force answer over that
//    version's points, which node 0's adjacency at that version holds
// 5. Save and reload, then repeat steps 3 and 4 on the loaded graph

static constexpr size_t VERSIONS = 400;
static constexpr size_t DIMENSION = VERSIONS + 1;
static constexpr size_t K = 9; // node 0 and its 8 level 0 neighbors at M = 4

static_assert(Index::HISTORICAL_SLOTS >= VERSIONS,
              "The fixture must retain every version it creates");
static_assert(VERSIONS > std::numeric_limits<uint8_t>::max(),
              "The fixture must retain a long history");

// Point v lies on axis v at distance 1 / (v + 1) from the origin, so all pairwise
// distances differ
static std::vector<float> make_points() {
    std::vector<float> points(DIMENSION * (VERSIONS + 1), 0.0f);
    for (size_t v = 1; v <= VERSIONS; ++v) {
        points[DIMENSION * v + v] = float(1.0 / double(v + 1));
    }
    return points;
}

// Returns the neighbors in a stored adjacency list, which must exist.
static Adjacency adjacency_of(const Index &index, hnswlib::linklistsizeint *list) {
    require(list != nullptr, "a retained version has no adjacency");
    const size_t size = index.getListCount(list);
    const hnswlib::tableint *first = reinterpret_cast<const hnswlib::tableint *>(list + 1);
    return Adjacency(first, first + size);
}

// The exact answer over points 0 to version, ordered by distance and then label
static std::vector<hnswlib::labeltype> brute_force(const std::vector<float> &points,
                                                   const float *query, size_t version) {
    std::vector<std::pair<float, hnswlib::labeltype>> all;
    for (size_t label = 0; label <= version; ++label) {
        float distance = 0;
        for (size_t coordinate = 0; coordinate < DIMENSION; ++coordinate) {
            const float difference = points[DIMENSION * label + coordinate] - query[coordinate];
            distance += difference * difference;
        }
        all.push_back({distance, label});
    }
    std::sort(all.begin(), all.end());
    std::vector<hnswlib::labeltype> labels;
    for (size_t i = 0; i < std::min(K, all.size()); ++i) {
        labels.push_back(all[i].second);
    }
    return labels;
}

// Steps 3 and 4 of the long retained history check, on a built or a loaded index. context names
// which one in the failure messages.
static void check_versions(Index &index, const std::vector<float> &points,
                           const std::vector<Adjacency> &expected, const std::string &context) {
    const size_t retained = index.get_historical_count(0);
    require(retained == VERSIONS,
            context + ": node 0 doesn't retain one record per earlier version");
    require(retained > std::numeric_limits<uint8_t>::max(),
            context + ": node 0 doesn't retain a long history");
    require(index.minimum_valid_version_.load() == 0, context + ": a version expired");
    for (size_t version = 0; version <= VERSIONS; ++version) {
        require(adjacency_of(index, index.get_linklist0_version(0, version)) == expected[version],
                context + ": version " + std::to_string(version) +
                    " reconstructs the wrong adjacency");
        const float *origin = points.data();
        hnswlib::QueryStatus status = hnswlib::QueryStatus::Ok;
        auto result = index.searchKnnCloserFirst(origin, K, &status, nullptr, version);
        require(status == hnswlib::QueryStatus::Ok,
                context + ": version " + std::to_string(version) + " expired");
        std::vector<hnswlib::labeltype> labels;
        for (const auto &item : result) {
            labels.push_back(item.second);
        }
        require(labels == brute_force(points, origin, version),
                context + ": version " + std::to_string(version) + " differs from brute force");
    }
}

// Runs the long retained history check, saving its index in directory.
static void check_long_history(const std::filesystem::path &directory) {
    const std::vector<float> points = make_points();

    hnswlib::L2Space space(DIMENSION);
    auto index = std::make_unique<Index>(&space, VERSIONS + 1, 4, 50);
    index->setEf(VERSIONS + 1);

    // Insert node 0 at version 0, then one point per later version
    std::vector<Adjacency> expected;
    for (size_t version = 0; version <= VERSIONS; ++version) {
        index->addPoint(points.data() + DIMENSION * version, version, false, version);
        // Slot 0 holds the most recent adjacency list, which a lookup at the newest version returns
        expected.push_back(adjacency_of(*index, index->get_linklist0_version(0, version)));
        if (version > 0) {
            require(expected[version] != expected[version - 1],
                    "version " + std::to_string(version) + " didn't change node 0's adjacency");
        }
    }
    check_versions(*index, points, expected, "built");

    const std::filesystem::path path = directory / "long-history.bin";
    index->saveIndex(path.string());
    require(std::filesystem::file_size(path) == index->indexFileSize(),
            "serialized size estimate differs from actual file size");
    auto loaded = std::make_unique<Index>(&space, path.string(), false, 0, false, false);
    loaded->setEf(VERSIONS + 1);
    check_versions(*loaded, points, expected, "loaded");
    std::filesystem::remove(path);

    std::cout << "LONG_HISTORY: versions=" << VERSIONS
              << " retained=" << unsigned(loaded->get_historical_count(0)) << '\n';
}
#endif

// One step of the append loop at one level: appends the step's adjacency at version step * 3 and
// checks the history after preparation and after commit, then repairs the list within the same
// version and checks that the history is unchanged. level_snapshots holds the level's
// expected states.
static void append_then_repair(Index &index, int level, size_t step,
                               std::vector<Snapshot> &level_snapshots, size_t &comparisons) {
    const hnswlib::version_t version = step * 3;
    std::unique_lock<std::shared_mutex> lock(index.link_list_locks_[0]);
    const HistoryState before = history_state(index, level);
    const Adjacency incoming = next_adjacency(step, level, false);

    // Preparation removes only the oldest record when full, preserving the remaining chain
    const Index::PendingEviction pending =
        level == 0
            ? index.prepare_level0_eviction(0, version, incoming.data(), incoming.size())
            : index.prepare_upper_eviction(0, level, version, incoming.data(), incoming.size());
    require(pending.valid == (Index::HISTORICAL_SLOTS > 0),
            "eviction preparation has wrong validity");
    const HistoryState prepared = history_state(index, level);
    if constexpr (Index::HISTORICAL_SLOTS > 0) {
        const bool was_full = before.count == Index::HISTORICAL_SLOTS;
        require(prepared.count == before.count - (was_full ? 1 : 0),
                "preparation didn't remove exactly the oldest record when full");
        std::vector<hnswlib::version_t> expected = before.versions;
        if (was_full) {
            expected.pop_back();
        }
        require(prepared.versions == expected, "preparation changed more than the oldest record");
        require(pending.history == historical_list(index, level),
                "preparation selected the wrong history metadata");
        const bool prepared_full =
            level == 0 ? index.is_historical_full(0) : index.is_upper_historical_full(0, level);
        require(!prepared_full, "preparation left history full before committing its replacement");
        if (prepared.count == 0) {
            require(index.get_linklist_at_level_version(0, level, version - 1) == nullptr,
                    "an empty history returned a retained record");
        }
    }

    publish(index, level, incoming);
    index.commit_eviction(pending);
    const HistoryState committed = history_state(index, level);
    if constexpr (Index::HISTORICAL_SLOTS > 0) {
        std::vector<hnswlib::version_t> expected = prepared.versions;
        expected.insert(expected.begin(), pending.old_version);
        require(committed.versions == expected,
                "commit didn't prepend exactly the preceding state");
        require(committed.count == prepared.count + 1, "commit didn't add exactly one record");
    }
    level_snapshots.push_back({version, incoming});
    check_history(index, level, level_snapshots, comparisons);

    // A second change in the same version must preserve every earlier ordered adjacency
    const Adjacency repaired = next_adjacency(step, level, true);
    index.update_delta_for_same_version(0, level, incoming.data(), incoming.size(), repaired.data(),
                                        repaired.size());
    publish(index, level, repaired);
    level_snapshots.back().adjacency = repaired;
    require(history_state(index, level) == committed,
            "same version repair changed history metadata");
    check_history(index, level, level_snapshots, comparisons);
}

// Runs steps 1 to 5 of the comment at the top of this file in one index, and the long retained
// history check at capacities above 400. The one argument is the folder for the saved indexes.
int main(int argc, char **argv) {
    try {
        require(argc == 2, "pass a directory for this test's temporary saved indexes");
        const std::filesystem::path directory = argv[1];
        std::filesystem::create_directories(directory);

        // Give node 0 both tested levels and enough existing neighbors for every generated
        // adjacency list
        hnswlib::L2Space space(1);
        std::unique_ptr<Index> index =
            std::make_unique<Index>(&space, 64, 16, 64, 17, false, false);
        for (size_t id = 0; id < 64; ++id) {
            const float value = id;
            index->addPoint(&value, id, 1, 0);
        }
        check_layout(*index);

        // Repair version 0 before allocating history so the unallocated path is checked at
        // both levels
        std::array<std::vector<Snapshot>, 2> snapshots;
        size_t comparisons = 0;
        size_t round_trips = 0;
        for (int level = 0; level < 2; ++level) {
            const Adjacency initial{1, 2, 3};
            const Adjacency repaired{3, 1};
            publish(*index, level, initial);
            index->update_delta_for_same_version(0, level, initial.data(), initial.size(),
                                                 repaired.data(), repaired.size());
            publish(*index, level, repaired);
            snapshots[level].push_back({0, repaired});
            require(historical_list(*index, level) == nullptr,
                    "same version repair allocated history on a new node");
            check_history(*index, level, snapshots[level], comparisons);
        }

        // Explicitly allocated empty lists must remain empty during repair and through save
        // and load
        if constexpr (Index::HISTORICAL_SLOTS > 0) {
            for (int level = 0; level < 2; ++level) {
                std::unique_lock<std::shared_mutex> lock(index->link_list_locks_[0]);
                if (level == 0) {
                    index->ensure_historical_list(0);
                } else {
                    index->ensure_upper_historical_list(0, level);
                }
                const HistoryState empty{0, {}};
                require(history_state(*index, level) == empty,
                        "new metadata doesn't initialize empty history");
                const Adjacency incoming{2, 3};
                const Adjacency &current = snapshots[level].back().adjacency;
                index->update_delta_for_same_version(0, level, current.data(), current.size(),
                                                     incoming.data(), incoming.size());
                publish(*index, level, incoming);
                snapshots[level].back().adjacency = incoming;
                require(history_state(*index, level) == empty,
                        "same version repair changed empty history");
                check_history(*index, level, snapshots[level], comparisons);
            }
        }
        reload_index(index, space, directory, snapshots, comparisons);
        ++round_trips;

        // Fill history and continue evicting oldest records through repeated capacity turnovers
        const size_t steps = std::max(size_t(8), size_t(Index::HISTORICAL_SLOTS) * 3 + 3);
        for (size_t step = 1; step <= steps; ++step) {
            for (int level = 0; level < 2; ++level) {
                append_then_repair(*index, level, step, snapshots[level], comparisons);
            }
            const size_t oldest = step - std::min(step, size_t(Index::HISTORICAL_SLOTS));
            require(index->minimum_valid_version_ == snapshots[0][oldest].version,
                    "minimum valid version doesn't follow the oldest retained local state");

            if (step == 8) {
                report_common_allocation(*index, snapshots);
            }

            // Resume from loaded storage before and after the retention bound is reached
            if (step == 1 || step == Index::HISTORICAL_SLOTS ||
                step == size_t(Index::HISTORICAL_SLOTS) + 1 ||
                step == size_t(Index::HISTORICAL_SLOTS) * 2 + 1 || step == steps) {
                reload_index(index, space, directory, snapshots, comparisons);
                ++round_trips;
            }
        }
#if HISTORY_TEST_MAX_VERSIONS > 400
        check_long_history(directory);
#endif
        std::cout << "PASS: MAX_VERSIONS=" << unsigned(Index::MAX_VERSIONS)
                  << " transitions=" << steps << " levels=2 adjacency_checks=" << comparisons
                  << " reloads=" << round_trips
                  << " metadata_bytes=" << sizeof(Index::HistoricalList) << '\n';
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "FAIL: MAX_VERSIONS=" << unsigned(Index::MAX_VERSIONS) << " " << error.what()
                  << '\n';
        return 1;
    }
}
