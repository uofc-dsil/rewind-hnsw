// Allocation failure regression for packed adjacency history
//
// Fail each malloc in preparation and in repairing a delta within one version at levels 0 and 1.
// Each failure must preserve the most recent adjacency list, the packed history buffer and bytes,
// retained adjacency and the minimum valid version. Successful retries must match an index with no
// failures. Sparse versions, empty lists, wrapping, offset table growth and wide offsets are
// exercised at the capacities registered by CMake.
//
// The linker redirects this executable's malloc calls via --wrap=malloc.

#include <hnswlib/hnswlib.h>

#include <cstdlib>
#include <cstring>
#include <iostream>
#include <mutex>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <vector>

using Index = hnswlib::HierarchicalNSW<float>;
using Adjacency = std::vector<hnswlib::tableint>;

// True while update() runs, so only the allocations of the update under test are counted
static bool watching = false;
// The number of the watched malloc call that fails, counted from 1. 0 means none fails
static size_t fail_call = 0;
// The watched malloc calls made so far by the current update
static size_t calls = 0;

extern "C" void *__real_malloc(size_t size);

// Every malloc of this executable comes here (the linker's --wrap=malloc). While watching, the call
// numbered fail_call returns nullptr, as malloc does when memory runs out.
extern "C" void *__wrap_malloc(size_t size) {
    if (watching && ++calls == fail_call) {
        return nullptr;
    }
    return __real_malloc(size);
}

// Throws std::logic_error with the message when the condition is false. main catches it and fails.
static void require(bool condition, const std::string &message) {
    if (!condition) {
        throw std::logic_error(message);
    }
}

// What a failed update must leave as it was for node 0 at one level: the version of its newest
// adjacency list, the minimum valid version, the number of history records, and for each version
// up to the one updated, whether it can be found and its adjacency list.
struct State {
    hnswlib::version_t version;
    hnswlib::version_t floor;
    size_t count;
    std::vector<bool> available;
    std::vector<Adjacency> lists;
    // Two states are equal when every field is equal.
    bool operator==(const State &) const = default;
};

// Returns node 0's slot for its newest adjacency list at the level.
static char *slot0(Index &index, int level) {
    if (level == 0) {
        return index.get_slot0(0);
    }
    return index.get_upper_slot0(0, level);
}

// Returns node 0's packed history at the level, or nullptr when it has none yet.
static Index::HistoricalList *history(Index &index, int level) {
    if (level == 0) {
        return index.get_historical_list(0);
    }
    return index.get_upper_historical_list(0, level);
}

// Returns the State of node 0 at the level, looking up every version from 0 to last.
static State capture(Index &index, int level, size_t last) {
    Index::HistoricalList *history_list = history(index, level);
    size_t record_count = 0;
    if (history_list != nullptr) {
        record_count = size_t(history_list->count);
    }
    State state{index.get_entry_version(slot0(index, level)),
                index.minimum_valid_version_,
                record_count,
                {},
                {}};
    for (size_t version = 0; version <= last; ++version) {
        char *entry = nullptr;
        if (level == 0) {
            entry = index.find_ring_buffer_entry(0, version);
        } else {
            entry = index.find_ring_buffer_entry_higher(0, level, version);
        }
        state.available.push_back(entry != nullptr);
        if (entry == nullptr) {
            state.lists.push_back(Adjacency{});
        } else {
            const auto *first = index.get_entry_adj_list(entry);
            state.lists.push_back(Adjacency(first, first + index.get_entry_adj_size(entry)));
        }
    }
    return state;
}

// Returns the bytes of node 0's packed history at the level: its header, then each record's offset
// and the record itself. Include metadata and occupied records so a failed compaction, growth or
// repair can't pass on count alone.
static std::vector<char> packed_bytes(Index &index, int level) {
    Index::HistoricalList *history_list = history(index, level);
    if (history_list == nullptr) {
        return {};
    }
    const char *header = reinterpret_cast<char *>(history_list);
    std::vector<char> bytes(header, header + sizeof(*history_list));
    for (size_t i = 0; i < history_list->count; ++i) {
        const auto offset = index.history_record_offset(history_list, i);
        const char *offset_data = reinterpret_cast<const char *>(&offset);
        bytes.insert(bytes.end(), offset_data, offset_data + sizeof(offset));
        const char *record = index.history_record(history_list, i);
        bytes.insert(bytes.end(), record, record + index.delta_slot_size(record));
    }
    return bytes;
}

// Writes incoming as node 0's newest adjacency list at the level.
static void publish(Index &index, int level, const Adjacency &incoming) {
    if (!incoming.empty()) {
        std::memcpy(index.get_entry_adj_list(slot0(index, level)), incoming.data(),
                    incoming.size() * sizeof(hnswlib::tableint));
    }
    if (level == 0) {
        index.set_slot0_adj_size(0, incoming.size());
    } else {
        index.set_upper_slot0_adj_size(0, level, incoming.size());
    }
}

// Gives node 0 the adjacency list incoming at the level and version, as an insert would: a repair
// of the delta when version equals the version of node 0's newest list, else a new history record.
// The watched malloc call numbered fail_at fails (0 for none). Returns false when the update threw
// std::bad_alloc or std::runtime_error.
static bool update(Index &index, int level, size_t version, const Adjacency &incoming,
                   size_t fail_at) {
    std::unique_lock<std::shared_mutex> lock(index.link_list_locks_[0]);
    watching = true;
    calls = 0;
    fail_call = fail_at;
    try {
        char *current = slot0(index, level);
        if (version == index.get_entry_version(current)) {
            index.update_delta_for_same_version(0, level, index.get_entry_adj_list(current),
                                                index.get_entry_adj_size(current), incoming.data(),
                                                incoming.size());
            publish(index, level, incoming);
        } else {
            const auto pending =
                level == 0
                    ? index.prepare_level0_eviction(0, version, incoming.data(), incoming.size())
                    : index.prepare_upper_eviction(0, level, version, incoming.data(),
                                                   incoming.size());
            publish(index, level, incoming);
            index.commit_eviction(pending);
        }
    } catch (const std::bad_alloc &) {
        watching = false;
        return false;
    } catch (const std::runtime_error &) {
        watching = false;
        return false;
    }
    watching = false;
    return true;
}

// How often each storage state was reached across all the updates, so main can require that the
// test reached every state it is meant to cover.
struct Coverage {
    size_t failures = 0;
    size_t repairs = 0;
    size_t empty = 0;
    size_t full = 0;
    size_t wrapped = 0;
    size_t table_growth = 0;
    size_t buffer_growth = 0;
    size_t wide = 0;
};

// Returns the adjacency list that node 0 gets at one step and repair. Large records fill the
// level's whole list (2 * M at level 0, M above). Otherwise every fifth step gets an empty list and
// the others 1 to 12 neighbors.
static Adjacency next_adjacency(size_t M, bool large_records, int level, size_t step, int repair) {
    size_t length = 0;
    if (large_records) {
        if (level == 0) {
            length = 2 * M;
        } else {
            length = M;
        }
    } else if (step % 5 != 0) {
        length = 1 + (step + repair) % 12;
    }
    Adjacency incoming;
    for (size_t i = 0; i < length; ++i) {
        incoming.push_back(1 + (i + step + repair) % 15);
    }
    return incoming;
}

// Counts the storage states node 0's history is in before an update: empty or not allocated, full,
// wrapped around its ring, and holding records when the update is a repair.
static void count_states_before(const Index::HistoricalList *old_history, int repair,
                                Coverage &coverage) {
    if (old_history == nullptr || old_history->count == 0) {
        coverage.empty += 1;
    }
    if (old_history != nullptr && old_history->count == Index::HISTORICAL_SLOTS) {
        coverage.full += 1;
    }
    if (old_history != nullptr && old_history->head + old_history->count > old_history->capacity) {
        coverage.wrapped += 1;
    }
    if (repair != 0 && old_history != nullptr && old_history->count != 0) {
        coverage.repairs += 1;
    }
}

// Counts what node 0's history shows after an update: a larger offset table, a larger record
// buffer, and whether its offsets take four bytes.
static void count_growth_after(const Index::HistoricalList *new_history, size_t old_capacity,
                               size_t old_buffer, Coverage &coverage) {
    if (new_history != nullptr && old_capacity != 0 && new_history->capacity > old_capacity) {
        coverage.table_growth += 1;
    }
    if (new_history != nullptr && old_buffer != 0 && new_history->arena_capacity > old_buffer) {
        coverage.buffer_growth += 1;
    }
    if (new_history != nullptr && new_history->offset_bytes == sizeof(uint32_t)) {
        coverage.wide += 1;
    }
}

// Updates node 0 at levels 0 and 1 over many sparse versions, twice per version (the second a
// repair). Each update first fails at every malloc call in turn, and each failure must leave the
// state as it was, then succeeds and must match the same update on an index with no failures.
static void exercise(size_t M, bool large_records, Coverage &coverage) {
    hnswlib::L2Space space(1);
    Index index(&space, 16, M, 64, 17, false, false);
    Index reference(&space, 16, M, 64, 17, false, false);
    for (size_t id = 0; id < 16; ++id) {
        const float value = id;
        index.addPoint(&value, id, 1, 0);
        reference.addPoint(&value, id, 1, 0);
    }
    size_t steps = size_t(Index::HISTORICAL_SLOTS) * 2 + 5;
    if (large_records) {
        steps = size_t(Index::HISTORICAL_SLOTS) + 8;
    }
    for (int level = 0; level < 2; ++level) {
        for (size_t step = 0; step < steps; ++step) {
            const size_t version = step * 3;
            for (int repair = 0; repair < 2; ++repair) {
                Adjacency incoming = next_adjacency(M, large_records, level, step, repair);
                const State before = capture(index, level, version);
                auto *old_history = history(index, level);
                const auto before_bytes = packed_bytes(index, level);
                size_t old_capacity = 0;
                size_t old_buffer = 0;
                if (old_history != nullptr) {
                    old_capacity = old_history->capacity;
                    old_buffer = old_history->arena_capacity;
                }
                count_states_before(old_history, repair, coverage);
                for (size_t fail_at = 1;; ++fail_at) {
                    if (update(index, level, version, incoming, fail_at)) {
                        require(calls < fail_at,
                                "an injected allocation failure was silently ignored");
                        break;
                    }
                    ++coverage.failures;
                    require(history(index, level) == old_history &&
                                packed_bytes(index, level) == before_bytes &&
                                capture(index, level, version) == before,
                            "failed update changed state at level " + std::to_string(level) +
                                " version " + std::to_string(version) + " repair " +
                                std::to_string(repair));
                    require(fail_at < 8, "unexpected allocation count");
                }
                require(update(reference, level, version, incoming, 0), "reference update failed");
                require(capture(index, level, version) == capture(reference, level, version),
                        "retry differs from the reference");
                Index::HistoricalList *new_history = history(index, level);
                count_growth_after(new_history, old_capacity, old_buffer, coverage);
                if (old_history == nullptr && new_history != nullptr) {
                    const char *first_record = index.history_record(new_history, 0);
                    require(new_history->arena_capacity == 2 * index.delta_slot_size(first_record),
                            "first allocation no longer uses twice the encoded record size");
                }
            }
        }
    }
}

// Runs the exercise for M 16, and with large records for M 127 at capacity 100, then requires that
// every storage state was reached and prints the coverage counts.
int main() {
    try {
        Coverage coverage;
        exercise(16, false, coverage);
        if constexpr (Index::MAX_VERSIONS == 100) {
            exercise(127, true, coverage);
        }
        require(coverage.failures > 0 && coverage.repairs > 0 && coverage.empty > 0 &&
                    coverage.full > 0 && coverage.wrapped > 0 && coverage.buffer_growth > 0,
                "required storage states weren't reached");
        if constexpr (Index::MAX_VERSIONS >= 4) {
            require(coverage.table_growth > 0, "offset table didn't grow");
        }
        if constexpr (Index::MAX_VERSIONS == 100) {
            require(coverage.wide > 0, "wide offsets weren't reached");
        }
        std::cout << "PASS capacity=" << unsigned(Index::MAX_VERSIONS)
                  << " failures=" << coverage.failures << " repairs=" << coverage.repairs
                  << " empty=" << coverage.empty << " full=" << coverage.full
                  << " wrapped=" << coverage.wrapped << " table_growth=" << coverage.table_growth
                  << " buffer_growth=" << coverage.buffer_growth << " wide=" << coverage.wide
                  << '\n';
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
