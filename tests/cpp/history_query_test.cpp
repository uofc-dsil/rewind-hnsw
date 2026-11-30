// Focused regressions for historical query paths and eviction publication
//
// 1. All three query APIs follow mixed local histories, including filtered and deleted
//    routing nodes
// 2. Upper level expiration stops traversal, while a strict query rejects before traversal
// 3. Base level expiration propagates through each query API
// 4. A query at a retained upper level version waits for eviction commit and reconstructs the
//    expected state
// 5. A query at an evicted upper level version waits for eviction commit and reports expiration
// 6. A query at a retained base level version waits for eviction commit and reconstructs the
//    expected state
// 7. A query at an evicted base level version waits for eviction commit and reports expiration
// A plain target repeats case 1 against the production header without observers
// Explicit adjacency makes every required route deliberate and dataset free
//
// CMake builds the plain target at HNSW_MAX_VERSIONS=3 and observed targets at
// capacities 2 to 512
// Observers exist only in generated header copies and don't change lookup decisions
// These schedules verify local publication and expiration, without holding history for an
// entire query
// Build: make -C build history_query_tests -j2
// Run: (cd build && ctest -R '^history_query_test' --output-on-failure)
// Run one scenario: ./build/history_query_test_3 paths

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstring>
#include <exception>
#include <iostream>
#include <memory>
#include <mutex>
#include <queue>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

// Declare the observers before including the generated header that calls them
namespace history_query_test {
template <class Index, class Lookup> char *read(const Index &, unsigned, int, size_t, Lookup);

template <class Index> void before_read_lock(const Index &, unsigned);

template <class Index> void prepared(const Index &, unsigned, int);

void committed(const void *);
void record_read(size_t);
void begin_decode();
} // namespace history_query_test

#include <hnswlib/hnswlib.h>

using Index = hnswlib::HierarchicalNSW<float>;
using Adjacency = std::vector<hnswlib::tableint>;
using Results = std::vector<std::pair<float, hnswlib::labeltype>>;
static_assert(Index::HISTORICAL_SLOTS > 0, "The query path fixture needs historical storage");
#ifdef HISTORY_QUERY_TRACE
static_assert(Index::MAX_VERSIONS == HISTORY_QUERY_CAPACITY);
#endif

// Let callers join worker threads before reporting a failed check
static void require(bool condition, const std::string &message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

static constexpr const char *API_NAMES[] = {"searchKnn", "searchKnnCloserFirst",
                                            "searchStopConditionClosest"};

// One actual adjacency lookup, including the record versions scanned and applied
struct Visit {
    std::string scenario;
    size_t node;
    size_t requested;
    int level;
    size_t count = 0;
    bool available = false;
    bool decoding = false;
    size_t selected = 0;
    std::vector<size_t> scanned;
    std::vector<size_t> deltas;
    Adjacency adjacency;
};

// The writer pauses after real preparation while still holding the production node latch
// A failed reader try_lock_shared proves contention before the writer is allowed to commit
struct EvictionGate {
    const Index *index;
    int level;
    std::mutex mutex;
    std::condition_variable changed;
    bool at_preparation = false;
    bool attempted_read = false;
    bool contended = false;
    bool release_writer = false;
    bool committed = false;
    bool writer_done = false;
    bool reader_done = false;
    bool prepared_empty = false;
    size_t prepared_count = 0;
    size_t guarded_reads = 0;
    const void *history = nullptr;
    std::exception_ptr writer_error;
    std::exception_ptr reader_error;
};

namespace history_query_test {
thread_local std::vector<Visit> *visits = nullptr;
thread_local Visit *active = nullptr;
thread_local std::string scenario;
thread_local EvictionGate *writer_gate = nullptr;
thread_local EvictionGate *reader_gate = nullptr;

// Capture the real lookup without changing its selected state or reverse delta sequence
template <class I, class Lookup>
char *read(const I &index, unsigned node, int level, size_t requested, Lookup lookup) {
    if (visits == nullptr) {
        return lookup();
    }
    if (reader_gate != nullptr && reader_gate->index == &index && node == 0 &&
        level == reader_gate->level) {
        std::lock_guard<std::mutex> guard(reader_gate->mutex);
        require(reader_gate->committed,
                "reader entered history lookup before replacement was committed");
        ++reader_gate->guarded_reads;
    }

    Visit visit;
    visit.scenario = scenario;
    visit.node = node;
    visit.level = level;
    visit.requested = requested;
    visit.count = level == 0 ? index.get_historical_count(node)
                             : index.get_upper_historical_count(node, level);

    // Restore the surrounding observation even if the production lookup throws
    Visit *previous = active;
    active = &visit;
    char *result;
    try {
        result = lookup();
    } catch (...) {
        active = previous;
        throw;
    }
    active = previous;
    if (result) {
        visit.available = true;
        visit.selected = index.get_entry_version(result);
        const hnswlib::tableint *begin = index.get_entry_adj_list(result);
        visit.adjacency.assign(begin, begin + index.get_entry_adj_size(result));
    }
    visits->push_back(std::move(visit));
    return result;
}

// Called by the header for each history record it reads during a lookup. Records read before
// decoding starts are retention checks, the ones after it are deltas applied.
void record_read(size_t version) {
    if (active == nullptr) {
        return;
    }
    if (active->decoding) {
        active->deltas.push_back(version);
    } else {
        active->scanned.push_back(version);
    }
}

// Called by the header when the lookup starts applying deltas to rebuild an older state.
void begin_decode() {
    if (active != nullptr) {
        active->decoding = true;
    }
}

// Record an actual failed shared lock attempt before releasing the paused writer
template <class I> void before_read_lock(const I &index, unsigned node) {
    EvictionGate *gate = reader_gate;
    if (gate == nullptr || gate->index != &index || node != 0) {
        return;
    }
    std::lock_guard<std::mutex> guard(gate->mutex);
    if (gate->attempted_read) {
        return;
    }
    const bool acquired = index.link_list_locks_[node].try_lock_shared();
    if (acquired) {
        index.link_list_locks_[node].unlock_shared();
    }
    gate->attempted_read = true;
    gate->contended = !acquired;
    gate->changed.notify_all();
}

// Pause at the production preparation boundary while the writer still owns the node latch
template <class I> void prepared(const I &index, unsigned node, int level) {
    EvictionGate *gate = writer_gate;
    if (gate == nullptr || gate->index != &index || node != 0 || level != gate->level) {
        return;
    }
    std::unique_lock<std::mutex> guard(gate->mutex);
    const auto *history =
        level == 0 ? index.get_historical_list(node) : index.get_upper_historical_list(node, level);
    gate->history = level == 0 ? index.get_historical_list_slot_ptr(node)
                               : index.get_upper_historical_list_slot_ptr(node, level);
    gate->prepared_empty = history == nullptr || history->count == 0;
    gate->prepared_count = level == 0 ? index.get_historical_count(node)
                                      : index.get_upper_historical_count(node, level);
    gate->at_preparation = true;
    gate->changed.notify_all();
    gate->changed.wait(guard, [&] { return gate->release_writer; });
}

// Identify publication by the owner slot because appending can move the history allocation
void committed(const void *history) {
    EvictionGate *gate = writer_gate;
    if (gate == nullptr) {
        return;
    }
    std::lock_guard<std::mutex> guard(gate->mutex);
    if (gate->at_preparation && gate->history == history) {
        gate->committed = true;
    }
}
} // namespace history_query_test

// Expected local state retained independently of the production history
struct State {
    size_t version;
    Adjacency adjacency;
};

// Keep explicit topology and expected local states together for trace and result comparisons
struct Fixture {
    std::vector<float> points;
    int highest_level;
    hnswlib::L2Space space{1};
    Index index;
    std::vector<std::vector<std::vector<State>>> states;

    // Inserts one node per value at version 0, every node on levels 0 to level, with a search
    // width large enough to reach every node. The tests then set each adjacency list by hand.
    Fixture(std::vector<float> values, int level, bool strict = false)
        : points(std::move(values)), highest_level(level),
          index(&space, points.size() + 1, 4, 40, 17, false, strict),
          states(points.size(), std::vector<std::vector<State>>(level + 1)) {
        index.mult_ = 0.0;
        index.setEf(16);
        for (size_t node = 0; node < points.size(); ++node) {
            index.addPoint(&points[node], 100 + node, level, 0);
        }
    }

    // Writes adjacency as the node's newest list at the level, without touching its history.
    void publish(size_t node, int level, const Adjacency &adjacency) {
        char *slot = level == 0 ? index.get_slot0(node) : index.get_upper_slot0(node, level);
        if (!adjacency.empty()) {
            std::memcpy(index.get_entry_adj_list(slot), adjacency.data(),
                        adjacency.size() * sizeof(hnswlib::tableint));
        }
        if (level == 0) {
            index.set_slot0_adj_size(node, adjacency.size());
        } else {
            index.set_upper_slot0_adj_size(node, level, adjacency.size());
        }
    }

    // Sets the node's list at the level as its version 0 state, the first expected state.
    void initial(size_t node, int level, const Adjacency &adjacency) {
        publish(node, level, adjacency);
        states[node][level] = {{0, adjacency}};
    }

    // Gives the node a new list at the level and version the way an insert does: the newest list
    // moves into history, adjacency is published, and the expected states record the change.
    void append(size_t node, int level, size_t version, const Adjacency &adjacency) {
        std::unique_lock<std::shared_mutex> guard(index.link_list_locks_[node]);
        const Index::PendingEviction pending =
            level == 0
                ? index.prepare_level0_eviction(node, version, adjacency.data(), adjacency.size())
                : index.prepare_upper_eviction(node, level, version, adjacency.data(),
                                               adjacency.size());
        publish(node, level, adjacency);
        index.commit_eviction(pending);
        states[node][level].push_back({version, adjacency});
    }
};

// The version 0 list of a node at level 0 in mixed_history: nodes 2 and 4 link to node 3, every
// other node to node 2.
static Adjacency initial_base_adjacency(size_t node) {
    if (node == 2 || node == 4) {
        return Adjacency{3};
    }
    return Adjacency{2};
}

// The version 0 list of a node at level 1 in mixed_history: node 0 links to node 1, node 1 to
// node 2, every other node to node 0.
static Adjacency initial_upper_adjacency(size_t node) {
    if (node == 0) {
        return Adjacency{1};
    }
    if (node == 1) {
        return Adjacency{2};
    }
    return Adjacency{0};
}

// Version batches leave some lists at version 0, one history with one record and two histories
// past their retention bound. The historical route is upper nodes 0, 1, 2 followed by base nodes
// 2, 3, 4
static std::unique_ptr<Fixture> mixed_history(size_t last, bool strict = false) {
    auto fixture = std::make_unique<Fixture>(std::vector<float>{40, 30, 20, 10, 0, 50}, 1, strict);
    for (size_t node = 0; node < 6; ++node) {
        fixture->initial(node, 0, initial_base_adjacency(node));
        fixture->initial(node, 1, initial_upper_adjacency(node));
    }

    // Keep allocated empty history on two visited lists alongside unallocated history on
    // other lists
    {
        std::unique_lock<std::shared_mutex> guard(fixture->index.link_list_locks_[0]);
        fixture->index.ensure_upper_historical_list(0, 1);
    }

    {
        std::unique_lock<std::shared_mutex> guard(fixture->index.link_list_locks_[4]);
        fixture->index.ensure_historical_list(4);
    }

    // Retain the historical route while publishing different most recent adjacency on these
    // retained lists
    const size_t requested = last - Index::HISTORICAL_SLOTS;
    for (size_t version = 1; version <= last; ++version) {
        // At the requested version upper node 2 links to node 1 and base node 3 to node 4, the
        // states a query at that version must rebuild. Otherwise upper node 2 links to node 5, and
        // base node 3 links to node 5 at odd versions and to node 0 at even ones.
        Adjacency upper_node_2 = Adjacency{5};
        Adjacency base_node_3 = Adjacency{0u};
        if (version % 2 != 0) {
            base_node_3 = Adjacency{5u};
        }
        if (version == requested) {
            upper_node_2 = Adjacency{1};
            base_node_3 = Adjacency{4};
        }
        fixture->append(2, 1, version, upper_node_2);
        fixture->append(3, 0, version, base_node_3);
        if (version == last) {
            fixture->append(1, 1, version, {5});
        }
    }
    return fixture;
}

// Resolve a queried version from the independent local state sequence, including gaps
static const State &state_at(const std::vector<State> &states, size_t version) {
    const auto found = std::find_if(states.rbegin(), states.rend(),
                                    [&](const State &state) { return state.version <= version; });
    require(found != states.rend(), "fixture has no state for the requested version");
    return *found;
}

// Materialize the topology at the queried version directly so expected query results don't depend
// on reconstruction
static std::unique_ptr<Fixture> materialize(const Fixture &fixture, size_t version, bool deleted) {
    auto frozen = std::make_unique<Fixture>(fixture.points, fixture.highest_level);
    for (size_t node = 0; node < fixture.points.size(); ++node) {
        for (int level = 0; level <= fixture.highest_level; ++level) {
            frozen->initial(node, level, state_at(fixture.states[node][level], version).adjacency);
        }
    }
    if (deleted) {
        frozen->index.markDelete(103, 0);
    }
    return frozen;
}

// Exclude a node from results while still requiring the historical route to traverse it
struct LabelFilter : hnswlib::BaseFilterFunctor {
    // Allows every label except 103, the label of routing node 3.
    bool operator()(hnswlib::labeltype label) override {
        return label != 103;
    }
};

// Visit every reachable candidate so only topology and version selection determine the result
struct ExhaustiveStop : hnswlib::BaseSearchStopCondition<float> {
    // Keeps no results of its own, so the search's own result set is used
    void add_point_to_result(hnswlib::labeltype, const void *, float) override {}
    // Keeps no results of its own, so there is nothing to remove
    void remove_point_from_result(hnswlib::labeltype, const void *, float) override {}
    // Never stops early, so the search runs until its candidates run out
    bool should_stop_search(float, float) override {
        return false;
    }
    // Considers every candidate
    bool should_consider_candidate(float, float) override {
        return true;
    }
    // Never trims the result set
    bool should_remove_extra() override {
        return false;
    }
    // Keeps every result
    void filter_results(Results &) override {}
};

// Normalize the three public result containers for exact label and distance comparisons
static Results query(Index &index, int api, size_t version, bool filtered,
                     hnswlib::QueryStatus &status) {
    const float point = 0;
    LabelFilter filter;
    hnswlib::BaseFilterFunctor *allowed = filtered ? &filter : nullptr;
    Results result;
    if (api == 0) {
        std::priority_queue<std::pair<float, hnswlib::labeltype>> queue =
            index.searchKnn(&point, 6, &status, allowed, version);
        while (!queue.empty()) {
            result.push_back(queue.top());
            queue.pop();
        }
    } else if (api == 1) {
        result = index.searchKnnCloserFirst(&point, 6, &status, allowed, version);
    } else {
        ExhaustiveStop stop;
        result = index.searchStopConditionClosest(&point, stop, &status, allowed, version);
    }
    std::sort(result.begin(), result.end());
    return result;
}

// Check every observed read against the fixture's independent state and record version sequence
static void check_visits(const Fixture &fixture, const std::vector<Visit> &visits) {
#ifdef HISTORY_QUERY_TRACE
    require(!visits.empty(), "query didn't produce adjacency observations");
    for (const Visit &visit : visits) {
        const std::vector<State> &states = fixture.states.at(visit.node).at(visit.level);
        const size_t retained = std::min(states.size() - 1, size_t(Index::HISTORICAL_SLOTS));
        const size_t oldest = states.size() - 1 - retained;
        const bool available = visit.requested >= states[oldest].version;
        const std::string context = visit.scenario + " node " + std::to_string(visit.node) +
                                    " level " + std::to_string(visit.level);
        require(visit.available == available, context + " has wrong availability");
        if (available) {
            const State &expected = state_at(states, visit.requested);
            require(visit.selected == expected.version && visit.adjacency == expected.adjacency,
                    context + " returned the wrong local version or ordered adjacency");
        }

        // Retention reads the oldest record before any complete retained chain is decoded
        std::vector<size_t> versions;
        if (visit.requested < states.back().version) {
            for (size_t position = states.size() - 1; position > oldest;) {
                --position;
                versions.push_back(states[position].version);
                if (states[position].version <= visit.requested) {
                    break;
                }
            }
        }
        const std::vector<size_t> retention_reads =
            visit.requested < states.back().version && retained > 0
                ? std::vector<size_t>{states[oldest].version}
                : std::vector<size_t>{};
        require(visit.scanned == retention_reads,
                context + " checked retention against the wrong record");
        require(visit.deltas == (available ? versions : std::vector<size_t>{}),
                context + " applied the wrong delta chain");
        require(visit.count == retained, context + " observed the wrong retained count");
    }
#endif
}

// Limit observation to one query and clear its destination even when the query throws
static Results observed_query(Index &index, int api, size_t version, bool filtered,
                              hnswlib::QueryStatus &status, const std::string &scenario,
                              std::vector<Visit> &visits) {
    history_query_test::scenario = scenario;
    history_query_test::visits = &visits;
    try {
        Results result = query(index, api, version, filtered, status);
        history_query_test::visits = nullptr;
        return result;
    } catch (...) {
        history_query_test::visits = nullptr;
        throw;
    }
}

// Example:
//   Upper nodes 0, 1 and 2 have different local history states along the same historical route
//   Base nodes 2, 3 and 4 continue that route to the nearest point at external label 104
//   All three APIs must match the materialized snapshot even when routing node 3 is filtered
//   or deleted
static void test_paths() {
    for (size_t last : {size_t(Index::HISTORICAL_SLOTS) + 1, size_t(Index::HISTORICAL_SLOTS) + 2,
                        size_t(Index::HISTORICAL_SLOTS) * 2 + 2}) {
        // Repeat the route after repeated eviction checkpoints, for queries at both earlier and
        // most recent versions
        std::unique_ptr<Fixture> fixture = mixed_history(last);
        const size_t historical = last - Index::HISTORICAL_SLOTS;
        for (bool deleted : {false, true}) {
            if (deleted) {
                fixture->index.markDelete(103, historical);
            }
            for (size_t version : {historical, last}) {
                std::unique_ptr<Fixture> frozen = materialize(*fixture, version, deleted);
                for (int api = 0; api < 3; ++api) {
                    for (bool filtered : {false, true}) {
                        const std::string scenario = "last=" + std::to_string(last) +
                                                     " api=" + API_NAMES[api] +
                                                     " filter=" + std::to_string(filtered) +
                                                     " deleted=" + std::to_string(deleted);
                        hnswlib::QueryStatus actual_status;
                        hnswlib::QueryStatus frozen_status;
                        std::vector<Visit> visits;

                        const Results actual =
                            observed_query(fixture->index, api, version, filtered, actual_status,
                                           scenario, visits);
                        const Results expected =
                            query(frozen->index, api, 0, filtered, frozen_status);
                        check_visits(*fixture, visits);
                        const bool matches_snapshot = actual_status == hnswlib::QueryStatus::Ok &&
                                                      frozen_status == actual_status &&
                                                      actual == expected;
                        require(matches_snapshot,
                                scenario + " differs from the materialized graph");

                        // Matching results alone must not hide a different historical
                        // traversal path
                        if (version == historical) {
                            require(!actual.empty() && actual.front().second == 104,
                                    "historical route missed its nearest node");
#ifdef HISTORY_QUERY_TRACE
                            const std::vector<std::pair<size_t, int>> expected_path{
                                {0, 1}, {1, 1}, {2, 1}, {2, 0}, {3, 0}, {4, 0}};
                            std::vector<std::pair<size_t, int>> path;
                            for (const Visit &visit : visits) {
                                path.emplace_back(visit.node, visit.level);
                            }
                            require(path == expected_path,
                                    scenario + " didn't traverse the intended mixed history route");
#endif
                        }
                    }
                }
            }
        }
    }
}

// Example:
//   Version 2 is initially retained along the mixed historical route
//   One more append removes it at either upper node 2 or base node 3
//   Relaxed queries expire at that read, while strict queries reject before reading adjacency
static void test_expiration(int expired_level) {
    const size_t last = Index::HISTORICAL_SLOTS + 2;
    const size_t requested = 2;
    for (bool strict : {false, true}) {
        std::unique_ptr<Fixture> fixture = mixed_history(last, strict);
        if (expired_level == 0) {
            fixture->append(3, 0, last + 1, {0});
        } else {
            fixture->append(2, 1, last + 1, {5});
        }

        for (int api = 0; api < 3; ++api) {
            for (bool filtered : {false, true}) {
                hnswlib::QueryStatus status;
                std::vector<Visit> visits;
                const std::string scenario = "expiry level=" + std::to_string(expired_level) +
                                             " strict=" + std::to_string(strict) +
                                             " api=" + API_NAMES[api] +
                                             " filter=" + std::to_string(filtered);
                Results result = observed_query(fixture->index, api, requested, filtered, status,
                                                scenario, visits);
                require(status == hnswlib::QueryStatus::ExpiredVersion && result.empty(),
                        scenario + " didn't expire");

                if (strict) {
                    require(visits.empty(), "strict rejection reached adjacency traversal");
                } else {
                    check_visits(*fixture, visits);
                    require(!visits.back().available && visits.back().level == expired_level,
                            scenario + " failed at the wrong level");
                    if (expired_level > 0) {
                        const bool stopped_before_base =
                            std::none_of(visits.begin(), visits.end(),
                                         [](const Visit &visit) { return visit.level == 0; });
                        require(stopped_before_base, "upper expiration continued into level 0");
                    }
                }
            }
        }
    }
}

// Example:
//   Node 0 has full history at the selected level before another insertion begins
//   The writer pauses after preparation and a reader attempts the same node latch
//   After commit, the retained version reconstructs its state and the evicted version expires
//   The upper/base and retained/expired combinations are four separately selectable cases
static void test_eviction(int level, bool expired) {
    Fixture fixture({0, 10}, level);
    for (int current_level = 0; current_level <= level; ++current_level) {
        fixture.initial(0, current_level, {1});
        fixture.initial(1, current_level, {0});
    }
    const size_t last = Index::HISTORICAL_SLOTS + 2;
    for (size_t version = 1; version <= last; ++version) {
        fixture.append(0, level, version, {1});
    }
    if (level > 0) {
        // Select a nonpromoting upper level through the normal boolean addPoint route
        fixture.index.mult_ = 1.0;
        bool matched = false;
        for (unsigned seed = 1; seed < 1000 && !matched; ++seed) {
            fixture.index.level_generator_.seed(seed);
            matched = fixture.index.getRandomLevel(fixture.index.mult_) == level;
            if (matched) {
                fixture.index.level_generator_.seed(seed);
            }
        }
        require(matched, "couldn't select the writer's graph level");
    }
    const size_t requested = expired ? last - Index::HISTORICAL_SLOTS : last;
    EvictionGate gate{&fixture.index, level};
    std::vector<Visit> visits;
    Results result;
    hnswlib::QueryStatus status = hnswlib::QueryStatus::Ok;

    // Use actual insertion so the production reciprocal writer supplies the exclusive latch
    // Queries use only completed versions, even while the next insertion is paused
    std::thread writer([&] {
        history_query_test::writer_gate = &gate;
        try {
            const float point = 1;
            fixture.index.addPoint(&point, 102, false, last + 1);
        } catch (...) {
            gate.writer_error = std::current_exception();
        }
        std::lock_guard<std::mutex> guard(gate.mutex);
        gate.writer_done = true;
        gate.changed.notify_all();
    });

    // Start the reader only after preparation, releasing the writer on timeout so it can be joined
    std::unique_lock<std::mutex> guard(gate.mutex);
    const bool prepared = gate.changed.wait_for(
        guard, std::chrono::seconds(5), [&] { return gate.at_preparation || gate.writer_done; });
    if (!prepared || !gate.at_preparation) {
        gate.release_writer = true;
        gate.changed.notify_all();
        guard.unlock();
        writer.join();
        if (gate.writer_error) {
            std::rethrow_exception(gate.writer_error);
        }
        throw std::runtime_error(
            "writer didn't reach the requested production preparation boundary");
    }
    guard.unlock();
    std::thread reader([&] {
        history_query_test::reader_gate = &gate;
        try {
            result = observed_query(fixture.index, 0, requested, false, status,
                                    "reader during eviction", visits);
        } catch (...) {
            gate.reader_error = std::current_exception();
        }
        std::lock_guard<std::mutex> finished(gate.mutex);
        gate.reader_done = true;
        gate.changed.notify_all();
    });

    // Let the writer commit once the reader has attempted the latch, then collect both outcomes
    guard.lock();
    const bool attempted = gate.changed.wait_for(
        guard, std::chrono::seconds(5), [&] { return gate.attempted_read || gate.reader_done; });
    gate.release_writer = true;
    gate.changed.notify_all();
    guard.unlock();
    writer.join();
    reader.join();
    if (gate.writer_error) {
        std::rethrow_exception(gate.writer_error);
    }
    if (gate.reader_error) {
        std::rethrow_exception(gate.reader_error);
    }

    require(attempted && gate.attempted_read && gate.contended,
            "reader didn't observe the held production writer latch");
    require(gate.prepared_count == Index::HISTORICAL_SLOTS - 1,
            "preparation didn't exclude exactly one record");
    require(gate.prepared_empty == (Index::HISTORICAL_SLOTS == 1),
            "preparation didn't clear the list after evicting its only record");
    require(gate.committed && gate.guarded_reads > 0,
            "query didn't read the committed replacement");
    require(fixture.index.cur_element_count == 3, "production insertion didn't complete");
    if (expired) {
        require(status == hnswlib::QueryStatus::ExpiredVersion && result.empty(),
                "evicted request didn't expire after commit");
        require(!visits.back().available && visits.back().level == level,
                "eviction expired at the wrong read");
    } else {
        require(status == hnswlib::QueryStatus::Ok && result == Results{{0, 100}, {100, 101}},
                "retained request saw incomplete history or the uncommitted graph version");
        const auto found = std::find_if(visits.begin(), visits.end(), [&](const Visit &visit) {
            return visit.node == 0 && visit.level == level;
        });
        const bool reconstructed_committed_state =
            found != visits.end() && found->selected == last && found->adjacency == Adjacency{1} &&
            found->deltas == std::vector<size_t>{last};
        require(reconstructed_committed_state,
                "retained request didn't reconstruct through the newly committed delta");
    }
    std::cout << "SCHEDULE: prepared_count=" << gate.prepared_count
              << " prepared_empty=" << gate.prepared_empty << " reader_contended=" << gate.contended
              << " committed=" << gate.committed << " guarded_reads=" << gate.guarded_reads << '\n';
}

// Runs the scenario named by the one argument. Only paths runs on the plain target, which has no
// observers. A failed check throws, and main prints it and returns 1.
int main(int argc, char **argv) {
    try {
        require(argc == 2, "pass a scenario");
        const std::string scenario = argv[1];

        if (scenario == "paths") {
            test_paths();
        }
#ifdef HISTORY_QUERY_TRACE
        else if (scenario == "expiry-upper") {
            test_expiration(1);
        } else if (scenario == "expiry-base") {
            test_expiration(0);
        } else if (scenario == "eviction-upper-retained") {
            test_eviction(1, false);
        } else if (scenario == "eviction-upper-expired") {
            test_eviction(1, true);
        } else if (scenario == "eviction-base-retained") {
            test_eviction(0, false);
        } else if (scenario == "eviction-base-expired") {
            test_eviction(0, true);
        }
#endif
        else {
            throw std::runtime_error("unknown or uninstrumented scenario: " + scenario);
        }

        std::cout << "PASS: capacity=" << unsigned(Index::MAX_VERSIONS) << " case=" << scenario
                  << '\n';
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
