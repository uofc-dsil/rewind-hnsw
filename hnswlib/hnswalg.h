// Modified from hnswlib (https://github.com/nmslib/hnswlib, commit c1b9b79a) for Rewind-HNSW by Kaisong Huang and Victor Shea, 2025 to 2026.
#pragma once

#include "visited_list_pool.h"
#include "hnswlib.h"
#include <array>
#include <atomic>
#include <random>
#include <stdlib.h>
#include <assert.h>
#include <unordered_set>
#include <list>
#include <memory>
#include <shared_mutex>

#ifndef HNSW_MAX_VERSIONS
#define HNSW_MAX_VERSIONS 3
#endif

#ifndef HNSW_ENABLE_METRICS
#define HNSW_ENABLE_METRICS 1
#endif

namespace hnswlib {
typedef unsigned int tableint;
typedef unsigned int linklistsizeint;
typedef uint16_t adjlist_slot_t;  // Bounded reverse delta counts and positions in the saved history format
// Capacity is stored in adjlist_slot_t, so a larger value would wrap silently
static_assert(1 <= HNSW_MAX_VERSIONS && HNSW_MAX_VERSIONS <= std::numeric_limits<adjlist_slot_t>::max(),
              "HNSW_MAX_VERSIONS must be from 1 to the adjlist_slot_t maximum");
// The offset table capacity is a power of two in a uint16_t, and 32768 is the largest that fits
static_assert(HNSW_MAX_VERSIONS <= 32768, "HNSW_MAX_VERSIONS must be from 1 to 32768");
typedef size_t version_t;  // Version ID that the application supplies for each batch

template<typename dist_t>
class HierarchicalNSW : public AlgorithmInterface<dist_t> {
 public:
    static const tableint MAX_LABEL_OPERATION_LOCKS = 65536;
    static const unsigned char DELETE_MARK = 0x01;

    static const adjlist_slot_t MAX_VERSIONS = HNSW_MAX_VERSIONS;  // Local states per list, the most recent one plus up to MAX_VERSIONS minus 1 reverse deltas
    static const adjlist_slot_t HISTORICAL_SLOTS = MAX_VERSIONS > 0 ? MAX_VERSIONS - 1 : 0;  // Reverse deltas per list, also the entry point history size
    static constexpr adjlist_slot_t EMPTY_HEAD = std::numeric_limits<adjlist_slot_t>::max();  // Empty marker of the saved history format

    size_t max_elements_{0};
    mutable std::atomic<size_t> cur_element_count{0};  // current number of elements
    size_t size_data_per_element_{0};
    size_t size_links_per_element_{0};
    mutable std::atomic<size_t> num_deleted_{0};  // number of deleted elements
    size_t M_{0};
    size_t maxM_{0};
    size_t maxM0_{0};
    size_t ef_construction_{0};
    size_t ef_{ 0 };

    double mult_{0.0}, revSize_{0.0};
    int maxlevel_{0};

    std::unique_ptr<VisitedListPool> visited_list_pool_{nullptr};

    // Locks operations with element by label value
    mutable std::vector<std::mutex> label_op_locks_;

    // Lets searches copy the entry point together while entry point changes remain exclusive
    mutable std::shared_mutex global;
    mutable std::vector<std::shared_mutex> link_list_locks_;

    tableint enterpoint_node_{0};

    // A previous entry point and its activation version, one record of the entry point history
    struct HistoricalEntryPoint {
        version_t version{0};
        tableint node{0};
    };

    // The most recent entry point stays in enterpoint_node_ while previous entry points
    // are recorded only when a node with a higher level replaces it
    version_t enterpoint_version_{0};
    std::array<HistoricalEntryPoint, HISTORICAL_SLOTS> historical_entry_points_{};
    adjlist_slot_t historical_entry_point_count_{0};

    // Minimum valid version, the earliest graph version that hasn't lost retained state.
    // Strict queries reject earlier versions, and relaxed queries don't check it
    std::atomic<version_t> minimum_valid_version_{0};

    // Keep one snapshot consistency mode for the lifetime of the index
    const bool strict_snapshot_consistency_{false};

    size_t size_links_level0_{0};
    size_t offsetData_{0}, offsetLevel0_{0}, label_offset_{ 0 };

    // Sizes of the most recent adjacency list, stored in place in each node
    size_t size_single_linklist0_{0};  // Size of a single adjacency list at level 0
    size_t size_single_linklist_{0};   // Size of a single adjacency list at higher levels
    size_t size_version_header_{sizeof(version_t) + sizeof(linklistsizeint)};  // version ID + adjacency list length
    size_t size_ring_buffer_entry_header_{sizeof(version_t) + sizeof(linklistsizeint)};  // Alias for compatibility

    // Slot 0 holds the most recent adjacency list and the node's vector, read in place
    size_t size_slot0_{0};  // version ID and length, adjacency list, vector

    // Local history of one adjacency list. One allocation holds its metadata (this header), an offset
    // table used as a ring to locate each reverse delta, then the packed history buffer holding the
    // reverse deltas oldest first
    //
    //   [HistoricalList][offset table][packed history buffer: dead prefix | live records | free tail]
    //
    // Eviction drops the oldest reverse delta once the bounded capacity is full, and only advances
    // head and begin. reserve_history reclaims the dead prefix by compaction before it grows the buffer
    struct HistoricalList {
        uint32_t arena_capacity{0};  // Packed history buffer size in bytes
        uint32_t used{0};            // End of the newest record, where the free tail starts
        uint32_t begin{0};           // Start of the oldest live record, where the dead prefix ends
        uint16_t count{0};           // Retained reverse deltas, at most HISTORICAL_SLOTS
        uint16_t capacity{2};        // Offset table positions, always a power of two
        uint16_t head{0};            // Offset table position of the oldest reverse delta
        uint16_t offset_bytes{2};    // Offset entry width, 2 until live records need 32-bit offsets
    };
    size_t size_historical_slot_{0};      // Reconstructed list size, version ID and length plus adjacency list

    // Offsets within each level-0 inline node block
    size_t offset_slot0_{0};                    // Offset to slot 0 (always 0)
    size_t offset_historical_list_ptr_{0};      // Offset to the history pointer, null until the list has history
    size_t offset_delete_version_{0};           // Offset to the retirement version, meaningful only for a retired node

    // Upper levels use the same layout without the vector
    size_t size_upper_slot0_{0};                // Most recent upper level list with its version ID and length
    size_t size_upper_historical_slot_{0};      // Reconstructed upper level list, same size as slot 0

    // Offsets within each upper-level inline block
    size_t offset_upper_slot0_{0};              // Offset to slot 0 (always 0)
    size_t offset_upper_historical_list_ptr_{0}; // Offset to the history pointer, null until the list has history

    char *data_level0_memory_{nullptr};
    char **linkLists_{nullptr};
    std::vector<int> element_levels_;  // keeps level of each element

    // Each node stores its immutable vector once, in slot 0

    size_t data_size_{0};

    DISTFUNC<dist_t> fstdistfunc_;
    void *dist_func_param_{nullptr};

    mutable std::mutex label_lookup_lock;  // lock for label_lookup_
    std::unordered_map<labeltype, tableint> label_lookup_;

    std::default_random_engine level_generator_;
    std::default_random_engine update_probability_generator_;

    mutable std::atomic<long> metric_distance_computations{0};
    mutable std::atomic<long> metric_hops{0};

    // Inherited replacement setting. Supported Rewind-HNSW use keeps this false because
    // replacement and unmarking don't preserve versioned deletion boundaries.
    bool allow_replace_deleted_ = false;

    std::mutex deleted_elements_lock;  // Protects inherited replacement bookkeeping
    std::unordered_set<tableint> deleted_elements;  // Inherited replacement pool, dormant in supported Rewind-HNSW use

    // Description:
    //   Load a saved index and select its snapshot consistency mode.
    //
    // Inputs:
    //   s: Vector space compatible with the saved vector layout and distance type
    //   location: Path of the index file to load
    //   nmslib: Legacy compatibility argument that is currently ignored
    //   max_elements: Requested capacity, with values below the loaded node count using the saved capacity
    //   allow_replace_deleted: Enables the inherited replacement mode, which Rewind-HNSW doesn't currently support
    //   strict_snapshot_consistency: True for strict consistency or false for relaxed consistency
    //
    // Side effects and caller notes:
    //   Reads the saved graph and allocates its storage during construction. A load failure
    //   prevents construction from completing.
    //   The selected consistency mode isn't stored with the graph and remains fixed for
    //   the lifetime of this index.
    HierarchicalNSW(
        SpaceInterface<dist_t> *s,
        const std::string &location,
        bool nmslib = false,
        size_t max_elements = 0,
        bool allow_replace_deleted = false,
        bool strict_snapshot_consistency = false)
        : strict_snapshot_consistency_(strict_snapshot_consistency),
            allow_replace_deleted_(allow_replace_deleted) {
        loadIndex(location, s, max_elements);
    }


    // Description:
    //   Create an empty index and select its snapshot consistency mode.
    //
    // Inputs:
    //   s: Vector space that defines the stored vector layout and distance calculation
    //   max_elements: Maximum number of elements the index can store
    //   M: Graph connectivity setting used to derive the level degree limits
    //   ef_construction: Search breadth used while connecting new elements
    //   random_seed: Seed used for level generation and update probability
    //   allow_replace_deleted: Enables the inherited replacement mode, which Rewind-HNSW doesn't currently support
    //   strict_snapshot_consistency: True for strict consistency or false for relaxed consistency
    //
    // Side effects and caller notes:
    //   Allocates storage for max_elements during construction.
    //   The selected consistency mode remains fixed for the lifetime of this index.
    HierarchicalNSW(
        SpaceInterface<dist_t> *s,
        size_t max_elements,
        size_t M = 16,
        size_t ef_construction = 200,
        size_t random_seed = 100,
        bool allow_replace_deleted = false,
        bool strict_snapshot_consistency = false)
        : label_op_locks_(MAX_LABEL_OPERATION_LOCKS),
            link_list_locks_(max_elements),
            strict_snapshot_consistency_(strict_snapshot_consistency),
            element_levels_(max_elements),
            allow_replace_deleted_(allow_replace_deleted) {
        max_elements_ = max_elements;
        num_deleted_ = 0;
        data_size_ = s->get_data_size();
        fstdistfunc_ = s->get_dist_func();
        dist_func_param_ = s->get_dist_func_param();
        // Delta positions and the op count are one byte, and 2M must fit in one byte
        if (M > 127) {
            throw std::invalid_argument("M must be at most 127");
        }
        M_ = M;
        maxM_ = M_;
        maxM0_ = M_ * 2;
        ef_construction_ = std::max(ef_construction, M_);
        ef_ = 10;

        level_generator_.seed(random_seed);
        update_probability_generator_.seed(random_seed + 1);

        // Sizes of the fixed-size node layout and of reconstructed lists
        size_single_linklist0_ = maxM0_ * sizeof(tableint);
        size_single_linklist_ = maxM_ * sizeof(tableint);

        // Fixed-size level 0 node layout, read in place
        // [slot 0, the most recent adjacency list with its version ID and the vector]
        // [label]
        // [history pointer, or nullptr before the list has history]
        // [retirement version, ignored until the node is retired]
        //
        // History stays outside this layout, in one allocation for its metadata, offset table and reverse deltas

        size_slot0_ = size_version_header_ + size_single_linklist0_ + data_size_;

        // A reconstructed list holds the header and adjacency list only, since vectors are read from slot 0
        size_historical_slot_ = size_version_header_ + size_single_linklist0_;

        // Offsets within the inline per-node block
        offsetLevel0_ = 0;
        offset_slot0_ = 0;
        offsetData_ = offset_slot0_ + size_version_header_ + size_single_linklist0_;  // Points to vector data in slot 0
        label_offset_ = size_slot0_;  // Label immediately after slot 0
        offset_historical_list_ptr_ = size_slot0_ + sizeof(labeltype);
        offset_delete_version_ = offset_historical_list_ptr_ + sizeof(char*);

        // The retirement version is the final field in each level 0 node block
        size_links_level0_ = offset_delete_version_ + sizeof(version_t);
        size_data_per_element_ = size_links_level0_;

        data_level0_memory_ = (char *) malloc(max_elements_ * size_data_per_element_);
        if (data_level0_memory_ == nullptr)
            throw std::runtime_error("Not enough memory");

        cur_element_count = 0;

        visited_list_pool_ = std::unique_ptr<VisitedListPool>(new VisitedListPool(1, max_elements));

        // initializations for special treatment of the first node
        enterpoint_node_ = -1;
        maxlevel_ = -1;

        linkLists_ = (char **) malloc(sizeof(void *) * max_elements_);
        if (linkLists_ == nullptr)
            throw std::runtime_error("Not enough memory: HierarchicalNSW failed to allocate linklists");

        // Upper levels keep the most recent list in place and allocate history on demand
        // Fixed-size layout [slot 0, the most recent list][history pointer]
        // No vector data at upper levels

        // Slot 0 holds the most recent list with its version ID and length
        size_upper_slot0_ = size_version_header_ + size_single_linklist_;

        // A reconstructed upper level list has the same structure as slot 0
        size_upper_historical_slot_ = size_upper_slot0_;

        // Total per level, slot 0 and the history pointer
        size_links_per_element_ = size_upper_slot0_ + sizeof(char*);

        // Offsets within upper-level inline block
        offset_upper_slot0_ = 0;
        offset_upper_historical_list_ptr_ = size_upper_slot0_;

        mult_ = 1 / log(1.0 * M_);
        revSize_ = 1.0 / mult_;
    }


    ~HierarchicalNSW() {
        clear();
    }

    // Description:
    //   Release the current graph, upper levels, and retained adjacency history.
    //   Reset the element count, entry point history, minimum valid version, and visited
    //   list pool.
    //
    // Side effects and caller notes:
    //   Frees graph storage and leaves the object without usable node storage.
    //   The snapshot consistency mode selected during construction remains unchanged.
    //   loadIndex must rebuild graph storage before the object is used again.
    void clear() {
        if (data_level0_memory_ != nullptr) {
            for (tableint i = 0; i < cur_element_count; i++) {
                destroy_historical_list(get_historical_list(i));
            }
        }
        free(data_level0_memory_);
        data_level0_memory_ = nullptr;
        if (linkLists_ != nullptr) {
            for (tableint i = 0; i < cur_element_count; i++) {
                if (element_levels_[i] > 0 && linkLists_[i] != nullptr) {
                    for (int lvl = 1; lvl <= element_levels_[i]; lvl++) {
                        destroy_historical_list(get_upper_historical_list(i, lvl));
                    }
                    free(linkLists_[i]);
                }
            }
        }
        free(linkLists_);
        linkLists_ = nullptr;
        cur_element_count = 0;

        // Clear the entry point history and minimum valid version together with the graph data
        enterpoint_version_ = 0;
        historical_entry_point_count_ = 0;
        minimum_valid_version_ = 0;
        visited_list_pool_.reset(nullptr);
    }


    struct CompareByFirst {
        constexpr bool operator()(std::pair<dist_t, tableint> const& a,
            std::pair<dist_t, tableint> const& b) const noexcept {
            return a.first < b.first;
        }
    };


    void setEf(size_t ef) {
        ef_ = ef;
    }


    // Description:
    //   Raise the minimum valid version when lost history makes earlier versions incomplete.
    //   The version argument is the earliest version unaffected by that loss, and concurrent updates take
    //   the newer boundary so it never moves backward.
    void advanceMinimumValidVersion(version_t version) {
        version_t current = minimum_valid_version_;

        // Only replace the boundary when this version moves it forward
        while (current < version) {
            // Atomically replace the boundary when it still matches current using compare_exchange_weak
            // A failed comparison refreshes current so the loop can retry or stop
            if (minimum_valid_version_.compare_exchange_weak(current, version)) {
                return;
            }
        }
    }


    // Description:
    //   Select the newest entry point that was active at the queried version.
    //   Relaxed queries ignore the minimum valid version but still need a retained entry point.
    //
    // Inputs:
    //   version: Queried version
    //   entry_point: Output for the selected internal ID and unchanged when selection fails
    //
    // Returns:
    //   True when a valid entry point is available
    //   False when a strict query rejects the version, the graph is empty, or no retained
    //   entry point applies
    //
    // Side effects and caller notes:
    //   Copies entry point state under the global lock and releases it before traversal.
    //   Callers derive the starting level from element_levels_[entry_point], not maxlevel_.
    //   Search callers report false as QueryStatus::ExpiredVersion.
    //   A strict query doesn't retain or lock graph history for the rest of traversal.
    bool resolveQueryEntryPoint(version_t version, tableint& entry_point) const {
        // Strict queries reject versions below the minimum valid version
        // before waiting for the entry point state or starting traversal
        if (strict_snapshot_consistency_ && version < minimum_valid_version_) {
            return false;
        }

        std::shared_lock<std::shared_mutex> lock(global);

        // An empty graph has no valid starting node
        if ((signed)enterpoint_node_ == -1) {
            return false;
        }

        // Return the most recent entry point if it was already active at the queried version
        if (version >= enterpoint_version_) {
            entry_point = enterpoint_node_;
            return true;
        }

        // Search from newest to oldest for the last entry point that was active
        // by the queried version
        for (adjlist_slot_t i = historical_entry_point_count_; i > 0; i--) {
            const HistoricalEntryPoint& historical = historical_entry_points_[i - 1];
            if (historical.version <= version) {
                entry_point = historical.node;
                return true;
            }
        }

        return false;
    }


    inline std::mutex& getLabelOpMutex(labeltype label) const {
        // calculate hash
        size_t lock_id = label & (MAX_LABEL_OPERATION_LOCKS - 1);
        return label_op_locks_[lock_id];
    }


    inline labeltype getExternalLabel(tableint internal_id) const {
        labeltype return_label;
        memcpy(&return_label, (data_level0_memory_ + internal_id * size_data_per_element_ + label_offset_), sizeof(labeltype));
        return return_label;
    }


    inline void setExternalLabel(tableint internal_id, labeltype label) const {
        memcpy((data_level0_memory_ + internal_id * size_data_per_element_ + label_offset_), &label, sizeof(labeltype));
    }


    inline labeltype *getExternalLabeLp(tableint internal_id) const {
        return (labeltype *) (data_level0_memory_ + internal_id * size_data_per_element_ + label_offset_);
    }


    // ========================================================================
    // MOST RECENT ADJACENCY LIST AND LOCAL HISTORY ACCESSORS
    // ========================================================================

    // ---- Slot 0 accessors, the most recent adjacency list read in place ----

    // Slot 0, the most recent adjacency list
    inline char* get_slot0(tableint internal_id) const {
        return data_level0_memory_ + internal_id * size_data_per_element_ + offset_slot0_;
    }

    // Version at which the most recent list took effect
    inline version_t get_slot0_version(tableint internal_id) const {
        return *((version_t*)get_slot0(internal_id));
    }

    // Set the version at which the most recent list took effect
    inline void set_slot0_version(tableint internal_id, version_t version) const {
        *((version_t*)get_slot0(internal_id)) = version;
    }

    // Set only the logical live level 0 size, preserving flags in the upper bits.
    inline void set_slot0_adj_size(tableint internal_id, linklistsizeint size) const {
        if (size > maxM0_) {
            throw std::runtime_error("Live level 0 adjacency count exceeds maxM0");
        }
        linklistsizeint* header = (linklistsizeint*)(get_slot0(internal_id) + sizeof(version_t));
        setListCount(header, static_cast<unsigned short int>(size));
    }

    // Most recent adjacency list
    inline tableint* get_slot0_adj_list(tableint internal_id) const {
        return (tableint*)(get_slot0(internal_id) + size_version_header_);
    }

    // The node's vector, stored once in slot 0
    inline char* get_slot0_vector_data(tableint internal_id) const {
        return get_slot0(internal_id) + size_version_header_ + size_single_linklist0_;
    }

    // Set the node's vector in slot 0
    inline void set_slot0_vector_data(tableint internal_id, const void* vector_data) const {
        memcpy(get_slot0_vector_data(internal_id), vector_data, data_size_);
    }

    // ---- Local history, allocated when a list first retains a reverse delta ----

    // Address of the history pointer in the node layout
    inline HistoricalList** get_historical_list_slot_ptr(tableint internal_id) const {
        return (HistoricalList**)(data_level0_memory_ + internal_id * size_data_per_element_
                                  + offset_historical_list_ptr_);
    }

    // Level 0 local history, or nullptr before the first retained reverse delta
    inline HistoricalList* get_historical_list(tableint internal_id) const {
        return *get_historical_list_slot_ptr(internal_id);
    }

    // The caller holds the node's exclusive latch until its new state is published.
    inline HistoricalList* ensure_historical_list(tableint internal_id) {
        HistoricalList** slot = get_historical_list_slot_ptr(internal_id);
        if (*slot == nullptr) *slot = allocate_history();
        return *slot;
    }

    // The offset table starts right after the metadata header
    inline char* history_offset_table(const HistoricalList* history) const {
        return reinterpret_cast<char*>(const_cast<HistoricalList*>(history)) + sizeof(HistoricalList);
    }

    // Buffer offset stored at one physical offset table position
    inline uint32_t history_offset(const HistoricalList* history, size_t physical) const {
        if (history->offset_bytes == sizeof(uint16_t))
            return reinterpret_cast<uint16_t*>(history_offset_table(history))[physical];
        return reinterpret_cast<uint32_t*>(history_offset_table(history))[physical];
    }

    inline void set_history_offset(HistoricalList* history, size_t physical, uint32_t value) const {
        if (history->offset_bytes == sizeof(uint16_t)) {
            assert(value <= std::numeric_limits<uint16_t>::max());
            reinterpret_cast<uint16_t*>(history_offset_table(history))[physical] = static_cast<uint16_t>(value);
        } else {
            reinterpret_cast<uint32_t*>(history_offset_table(history))[physical] = value;
        }
    }

    // Physical offset table position of the reverse delta at a chronological index, where 0 is the oldest
    inline size_t history_position(const HistoricalList* history, size_t chronological) const {
        const size_t position = history->head + chronological;
        return position >= history->capacity ? position - history->capacity : position;
    }

    // Buffer offset of a record counted back from the newest, where 0 is the newest
    inline uint32_t history_record_offset(const HistoricalList* history, size_t newest_index) const {
        return history_offset(history, history_position(history, history->count - 1 - newest_index));
    }

    // The packed history buffer starts right after the offset table
    char* history_arena(const HistoricalList* history) const {
        return history_offset_table(history) + history->capacity * history->offset_bytes;
    }

    // Size the first packed history buffer at twice the first reverse delta. History allocated
    // without a first record holds only its metadata header and two offset positions until a record is appended
    HistoricalList* allocate_history(size_t first_record_size = 0) const {
        if (first_record_size > std::numeric_limits<uint32_t>::max() / 2)
            throw std::length_error("Initial packed history exceeds the supported arena extent");
        const uint32_t arena_capacity = static_cast<uint32_t>(2 * first_record_size);
        void* data = malloc(sizeof(HistoricalList) + 2 * sizeof(uint16_t) + arena_capacity);
        if (data == nullptr) throw std::bad_alloc();
        HistoricalList* history = new(data) HistoricalList{};
        history->arena_capacity = arena_capacity;
        return history;
    }

    // Record counted back from the newest, where 0 is the newest
    char* history_record(const HistoricalList* history, size_t newest_index) const {
        return history_arena(history) + history_record_offset(history, newest_index);
    }

    // Description:
    //   Make room for count records and for additional buffer bytes after the newest record.
    //   Nothing moves when the offset table, the free tail and the current offset width already fit.
    //   Otherwise live records move to the front of the buffer, reclaiming the dead prefix left by
    //   eviction. That compaction stays in place when the offset table, offset width and buffer size
    //   are still enough. A replacement allocation is used only when the offset table or buffer must
    //   grow or the live records need 32-bit offsets. Its offset table starts at position 0.
    //
    // Side effects and caller notes:
    //   Compacting before widening means an evicted prefix alone can't force 32-bit offsets.
    //   Existing wide tables stay wide.
    //   An oversized buffer or failed allocation throws before *owner or its contents change.
    //   A replacement frees the old allocation and updates *owner, so callers should reload it.
    void reserve_history(HistoricalList** owner, size_t count, size_t additional) const {
        HistoricalList* history = *owner;
        // Double the offset table until it has a position for every record
        size_t capacity = history->capacity;
        while (capacity < count) capacity *= 2;
        const size_t narrow_limit = std::numeric_limits<uint16_t>::max();
        const bool narrow = history->offset_bytes == sizeof(uint16_t);
        const size_t live = history->used - history->begin;
        if (additional > std::numeric_limits<uint32_t>::max() - live)
            throw std::length_error("Packed history exceeds the supported arena extent");
        const size_t required = live + additional;
        const size_t tail_required = size_t(history->used) + additional;

        // Keep everything in place when the free tail already fits at the current offset width
        if (capacity == history->capacity && tail_required <= history->arena_capacity &&
            (!narrow || tail_required <= narrow_limit)) return;

        // Choose the offset width and buffer size for the live records after compaction. A new buffer
        // starts at twice that size, and an existing one doubles until it fits
        const uint16_t offset_bytes = narrow && required <= narrow_limit ? sizeof(uint16_t) : sizeof(uint32_t);
        size_t arena_capacity = history->arena_capacity;
        if (arena_capacity == 0) {
            if (required > std::numeric_limits<uint32_t>::max() / 2)
                throw std::length_error("Initial packed history exceeds the supported arena extent");
            arena_capacity = 2 * required;
        }
        while (arena_capacity < required) {
            if (arena_capacity > std::numeric_limits<uint32_t>::max() / 2) {
                arena_capacity = required;
                break;
            }
            arena_capacity *= 2;
        }

        // Compact in place when only the dead prefix stands in the way
        if (capacity == history->capacity && arena_capacity == history->arena_capacity &&
            offset_bytes == history->offset_bytes) {
            memmove(history_arena(history), history_arena(history) + history->begin, live);
            for (size_t i = 0; i < history->count; ++i) {
                const size_t physical = history_position(history, i);
                set_history_offset(history, physical, history_offset(history, physical) - history->begin);
            }
            history->begin = 0;
            history->used = live;
            return;
        }

        // Otherwise copy the live records to the front of a larger allocation
        void* data = malloc(sizeof(HistoricalList) + capacity * offset_bytes + arena_capacity);
        if (data == nullptr) throw std::bad_alloc();
        HistoricalList* replacement = new(data) HistoricalList{};
        replacement->capacity = capacity;
        replacement->arena_capacity = arena_capacity;
        replacement->offset_bytes = offset_bytes;
        replacement->count = history->count;
        replacement->used = live;
        memcpy(history_arena(replacement), history_arena(history) + history->begin, live);
        for (size_t i = 0; i < history->count; ++i)
            set_history_offset(replacement, i,
                history_offset(history, history_position(history, i)) - history->begin);
        free(history);
        *owner = replacement;
    }

    // Append one record as the newest, allocating history sized for it when none exists.
    // Loading uses this to rebuild saved history
    void append_history_record(HistoricalList** owner, const char* data, size_t bytes) const {
        if (*owner == nullptr) *owner = allocate_history(bytes);
        reserve_history(owner, (*owner)->count + 1, bytes);
        HistoricalList* history = *owner;
        set_history_offset(history, history_position(history, history->count), history->used);
        memcpy(history_arena(history) + history->used, data, bytes);
        history->used += bytes;
        ++history->count;
    }

    // Replace the newest record. It ends the live records, so a larger replacement only needs
    // room for its extra bytes after the old record
    void replace_history_record(HistoricalList** owner, const char* data, size_t bytes) const {
        const size_t old_size = delta_slot_size(history_record(*owner, 0));
        reserve_history(owner, (*owner)->count, bytes > old_size ? bytes - old_size : 0);
        HistoricalList* history = *owner;
        const uint32_t offset = history_record_offset(history, 0);
        memcpy(history_arena(history) + offset, data, bytes);
        history->used = offset + bytes;
    }

    // Drop the oldest record by advancing head and begin past it. Removing the only record
    // resets the history to empty
    void remove_oldest_record(HistoricalList* history) const {
        history->head = history_position(history, 1);
        --history->count;
        if (history->count == 0) {
            history->head = 0;
            history->begin = 0;
            history->used = 0;
        } else {
            history->begin = history_offset(history, history->head);
        }
    }

    void destroy_historical_list(HistoricalList* history) const { free(history); }

    // Bytes requested from malloc for one history allocation, or 0 when there is none
    size_t history_requested_bytes(const HistoricalList* history) const {
        return history == nullptr ? 0 : sizeof(HistoricalList) + history->capacity * history->offset_bytes +
                                      history->arena_capacity;
    }

    // Number of retained level 0 reverse deltas, 0 before the list has history
    inline adjlist_slot_t get_historical_count(tableint internal_id) const {
        HistoricalList* history = get_historical_list(internal_id);
        return history == nullptr ? 0 : history->count;
    }

    // Whether the level 0 local history has reached its bounded capacity
    inline bool is_historical_full(tableint internal_id) const {
        return get_historical_count(internal_id) >= HISTORICAL_SLOTS;
    }

    // ---- Per-thread temporary buffers for encoding and applying reverse deltas ----
    // Encoding and reconstruction use separate buffers. The encode buffer holds the preceding
    // adjacency list (tableint[maxM0_]). The decode buffer, of size `size_historical_slot_`, holds one
    // reconstructed list laid out like slot 0 as [version:8B][length:4B][adjacency list] until the
    // thread's next reconstruction overwrites it. Readers treat the returned pointer like slot 0 with
    // no special case.

    inline tableint* get_encode_scratch() const {
        thread_local tableint* buf = nullptr;
        thread_local size_t buf_cap = 0;
        if (buf_cap < maxM0_) {
            // Free the buffer at thread exit, and allocate its replacement before freeing it so a failed
            // allocation keeps the old buffer
            struct Owner { ~Owner() { delete[] buf; buf = nullptr; buf_cap = 0; } };
            thread_local Owner owner;
            tableint* replacement = new tableint[maxM0_];
            delete[] buf;
            buf = replacement;
            buf_cap = maxM0_;
        }
        return buf;
    }

    inline char* get_decode_scratch() const {
        thread_local char* buf = nullptr;
        thread_local size_t buf_cap = 0;
        if (buf_cap < size_historical_slot_) {
            // Same ownership and growth order as the encode buffer
            struct Owner { ~Owner() { delete[] buf; buf = nullptr; buf_cap = 0; } };
            thread_local Owner owner;
            char* replacement = new char[size_historical_slot_];
            delete[] buf;
            buf = replacement;
            buf_cap = size_historical_slot_;
        }
        return buf;
    }

    // ---- Reverse delta encoding and application ----
    // Variable-size reverse delta layout
    //   [preceding version ID:8B][older length:4B][op_count:1B][(i:1B, u:4B)*op_count]
    // Each replacement (i, u) gives the older neighbor u at zero-based position i.
    // Applying the replacements to the newer list and keeping the older length reconstructs the older list.

    static constexpr size_t DELTA_OP_SIZE = sizeof(uint8_t) + sizeof(tableint);  // position i + older neighbor u = 5B

    // Encode a reverse delta at `out` and return the bytes written.
    // old_adj and old_size are the older list O being retained.
    // new_adj and new_size are the newer list N that slot 0 will hold.
    // The caller guarantees `out` holds the worst case
    //   size_version_header_ + sizeof(uint8_t) + maxM0_ * DELTA_OP_SIZE
    inline size_t encode_delta_slot(
        char* out,
        version_t old_version,
        const tableint* old_adj, linklistsizeint old_size,
        const tableint* new_adj, linklistsizeint new_size) const {
        // Write the preceding version ID and the older length
        *((version_t*)out) = old_version;
        *((linklistsizeint*)(out + sizeof(version_t))) = old_size;

        // Reserve op_count byte
        uint8_t* op_count_ptr = (uint8_t*)(out + size_version_header_);
        char* op_cursor = out + size_version_header_ + sizeof(uint8_t);
        uint8_t op_count = 0;

        // Record a replacement (i, u) for every position of O at which N differs.
        linklistsizeint common = std::min(old_size, new_size);
        for (linklistsizeint i = 0; i < common; i++) {
            if (old_adj[i] != new_adj[i]) {
                *((uint8_t*)op_cursor) = (uint8_t)i;
                *((tableint*)(op_cursor + sizeof(uint8_t))) = old_adj[i];
                op_cursor += DELTA_OP_SIZE;
                op_count++;
            }
        }
        // Positions of O at or beyond new_size are always recorded
        for (linklistsizeint i = common; i < old_size; i++) {
            *((uint8_t*)op_cursor) = (uint8_t)i;
            *((tableint*)(op_cursor + sizeof(uint8_t))) = old_adj[i];
            op_cursor += DELTA_OP_SIZE;
            op_count++;
        }

        *op_count_ptr = op_count;
        return size_version_header_ + sizeof(uint8_t) + (size_t)op_count * DELTA_OP_SIZE;
    }

    // Encoded size in bytes of a reverse delta, its header, op_count byte and replacements.
    inline size_t delta_slot_size(const char* slot) const {
        uint8_t op_count = *((const uint8_t*)(slot + size_version_header_));
        return size_version_header_ + sizeof(uint8_t) + (size_t)op_count * DELTA_OP_SIZE;
    }

    // Apply one reverse delta record in place. Each operation restores the older neighbor ID at one
    // position, turning the newer adjacency list into the record's older list
    inline void apply_reverse_delta(const char* record, tableint* adj) const {
        uint8_t op_count = *((const uint8_t*)(record + size_version_header_));
        const char* op_cursor = record + size_version_header_ + sizeof(uint8_t);
        for (uint8_t oi = 0; oi < op_count; oi++) {
            uint8_t pos = *((const uint8_t*)op_cursor);
            tableint old_id;
            memcpy(&old_id, op_cursor + sizeof(uint8_t), sizeof(old_id));
            adj[pos] = old_id;
            op_cursor += DELTA_OP_SIZE;
        }
    }

    // ---- Accessors shared by slot 0, reverse deltas and reconstructed lists ----

    // Version ID of a slot 0 list, reverse delta or reconstructed list
    inline version_t get_entry_version(char* entry) const {
        version_t version;
        memcpy(&version, entry, sizeof(version));
        return version;
    }

    // Set that version ID
    inline void set_entry_version(char* entry, version_t version) const {
        *((version_t*)entry) = version;
    }

    // Logical adjacency length of a slot 0 list, reverse delta or reconstructed list.
    // Every valid graph degree fits in the lower 16 bits. Live level 0 uses the
    // upper bits for flags, while the other entry types leave those bits unused.
    inline linklistsizeint get_entry_adj_size(char* entry) const {
        unsigned short size;
        memcpy(&size, entry + sizeof(version_t), sizeof(size));
        if (size > maxM0_) {
            throw std::runtime_error("Adjacency count exceeds maxM0");
        }
        return size;
    }

    // Set the full width adjacency length on a reverse delta, reconstructed list or upper level list.
    // Live level 0 must use set_slot0_adj_size so its flags remain intact.
    inline void set_entry_adj_size(char* entry, linklistsizeint size) const {
        *((linklistsizeint*)(entry + sizeof(version_t))) = size;
    }

    // Get pointer to adjacency list in an entry
    inline tableint* get_entry_adj_list(char* entry) const {
        return (tableint*)(entry + size_version_header_);
    }

    // Reconstruct the newest retained adjacency state whose version ID is no greater than
    // query_version into the per-thread decode buffer. A queried version older than the oldest reverse delta returns nullptr
    // before any reverse delta is applied. Otherwise slot 0 is copied and reverse deltas are applied
    // from the newest record back until a record's version ID is no greater than the queried version.
    // The caller holds the shared or exclusive node latch while it reads the returned buffer
    inline char* reconstruct_history(char* slot0, HistoricalList* history, version_t query_version) const {
        if (history == nullptr || history->count == 0) return nullptr;
        if (query_version < get_entry_version(history_record(history, history->count - 1))) return nullptr;

        char* scratch = get_decode_scratch();
        tableint* scratch_adj = (tableint*)(scratch + size_version_header_);
        linklistsizeint current_size = get_entry_adj_size(slot0);
        if (current_size > 0) {
            memcpy(scratch_adj, get_entry_adj_list(slot0), (size_t)current_size * sizeof(tableint));
        }

        // Step back one record at a time, stopping at the first one old enough for the queried version
        for (size_t position = 0; position < history->count; ++position) {
            char* entry = history_record(history, position);
            version_t v = get_entry_version(entry);
            linklistsizeint sz = get_entry_adj_size(entry);
            apply_reverse_delta(entry, scratch_adj);
            if (v <= query_version) {
                memcpy(scratch, &v, sizeof(v));
                memcpy(scratch + sizeof(version_t), &sz, sizeof(sz));
                return scratch;
            }
        }
        return nullptr;
    }

    // Level 0 adjacency list for query_version, read in place from slot 0 when it applies and otherwise
    // reconstructed from the local history
    inline char* find_ring_buffer_entry(tableint internal_id, version_t query_version) const {
        if (query_version >= get_slot0_version(internal_id)) return get_slot0(internal_id);
        return reconstruct_history(get_slot0(internal_id), get_historical_list(internal_id), query_version);
    }

    // Vector of a node at any version.
    // Vectors are immutable, and every version reads slot 0's vector.
    inline char *getDataByInternalId(tableint internal_id, size_t version) const {
        return get_slot0_vector_data(internal_id);
    }

    // Vector of a node, read from slot 0
    inline char *getDataByInternalId(tableint internal_id) const {
        return get_slot0_vector_data(internal_id);
    }

    // Prefetch the start of slot 0. History stays outside the fixed-size node layout, and the
    // address comes from the neighbor ID alone.
    inline void prefetchDataByInternalId(tableint internal_id) const {
#ifdef USE_SSE
        char* base_ptr = data_level0_memory_ + internal_id * size_data_per_element_;

        // Cache line 0: version header and start of the adjacency list
        _mm_prefetch(base_ptr, _MM_HINT_T0);

        // Cache lines 1 to 3 cover the adjacency list and vector
        _mm_prefetch(base_ptr + 64, _MM_HINT_T0);
        _mm_prefetch(base_ptr + 128, _MM_HINT_T0);
        _mm_prefetch(base_ptr + 192, _MM_HINT_T0);

        // For large vectors, prefetch more cache lines
        if (data_size_ > 256) {
            _mm_prefetch(base_ptr + 256, _MM_HINT_T0);
            _mm_prefetch(base_ptr + 320, _MM_HINT_T0);
        }
        if (data_size_ > 512) {
            _mm_prefetch(base_ptr + 384, _MM_HINT_T0);
            _mm_prefetch(base_ptr + 448, _MM_HINT_T0);
        }
#endif
    }

    // Prefetch at any version
    inline void prefetchDataByInternalId(tableint internal_id, version_t version) const {
#ifdef USE_SSE
        // Only slot 0 is prefetched, never history
        prefetchDataByInternalId(internal_id);
#endif
    }


    int getRandomLevel(double reverse_size) {
        std::uniform_real_distribution<double> distribution(0.0, 1.0);
        double r = -log(distribution(level_generator_)) * reverse_size;
        return (int) r;
    }

    size_t getMaxElements() {
        return max_elements_;
    }

    size_t getCurrentElementCount() {
        return cur_element_count;
    }

    size_t getDeletedCount() {
        return num_deleted_;
    }

    std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst>
    searchBaseLayer(tableint ep_id, const void *data_point, int layer, size_t version = 0) {
        VisitedList *vl = visited_list_pool_->getFreeVisitedList();
        vl_type *visited_array = vl->mass;
        vl_type visited_array_tag = vl->curV;

        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> top_candidates;
        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidateSet;

        dist_t lowerBound;
        if (!isMarkedDeleted(ep_id)) {
            dist_t dist = fstdistfunc_(data_point, getDataByInternalId(ep_id, version), dist_func_param_);
            top_candidates.emplace(dist, ep_id);
            lowerBound = dist;
            candidateSet.emplace(-dist, ep_id);
        } else {
            lowerBound = std::numeric_limits<dist_t>::max();
            candidateSet.emplace(-lowerBound, ep_id);
        }
        visited_array[ep_id] = visited_array_tag;

        while (!candidateSet.empty()) {
            std::pair<dist_t, tableint> curr_el_pair = candidateSet.top();
            if ((-curr_el_pair.first) > lowerBound && top_candidates.size() == ef_construction_) {
                break;
            }
            candidateSet.pop();

            tableint curNodeNum = curr_el_pair.second;

            std::shared_lock<std::shared_mutex> lock(link_list_locks_[curNodeNum]);

            int *data;
            
            // searchBaseLayer runs only during insertion through addPoint. Inserting at an expired version
            // isn't supported, and the lookups below don't check for nullptr.

            if (layer == 0) {
                data = (int*)get_linklist0_version(curNodeNum, version);
            } else {
                data = (int*)get_linklist_version(curNodeNum, layer, version);
            }
            size_t size = getListCount((linklistsizeint*)data);
            tableint *datal = (tableint *) (data + 1);
#ifdef USE_SSE
            _mm_prefetch((char *) (visited_array + *(data + 1)), _MM_HINT_T0);
            _mm_prefetch((char *) (visited_array + *(data + 1) + 64), _MM_HINT_T0);
            prefetchDataByInternalId(*datal, version);
            prefetchDataByInternalId(*(datal + 1), version);
#endif

            for (size_t j = 0; j < size; j++) {
                tableint candidate_id = *(datal + j);
#ifdef USE_SSE
                if (j + 1 < size) {
                    _mm_prefetch((char *) (visited_array + *(datal + j + 1)), _MM_HINT_T0);
                    prefetchDataByInternalId(*(datal + j + 1), version);
                }
#endif
                if (visited_array[candidate_id] == visited_array_tag) continue;
                visited_array[candidate_id] = visited_array_tag;
                char *currObj1 = (getDataByInternalId(candidate_id, version));

                dist_t dist1 = fstdistfunc_(data_point, currObj1, dist_func_param_);
                if (top_candidates.size() < ef_construction_ || lowerBound > dist1) {
                    candidateSet.emplace(-dist1, candidate_id);
#ifdef USE_SSE
                    prefetchDataByInternalId(candidateSet.top().second, version);
#endif

                    if (!isMarkedDeleted(candidate_id))
                        top_candidates.emplace(dist1, candidate_id);

                    if (top_candidates.size() > ef_construction_)
                        top_candidates.pop();

                    if (!top_candidates.empty())
                        lowerBound = top_candidates.top().first;
                }
            }
        }
        visited_list_pool_->releaseVisitedList(vl);

        return top_candidates;
    }


    template <bool bare_bone_search = true>
    std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst>
    searchBaseLayerST(
        tableint ep_id,
        const void *data_point,
        size_t ef,
        QueryStatus* status,
        BaseFilterFunctor* isIdAllowed = nullptr,
        BaseSearchStopCondition<dist_t>* stop_condition = nullptr,
        size_t version = 0) const {
        *status = QueryStatus::Ok;
        VisitedList *vl = visited_list_pool_->getFreeVisitedList();
        vl_type *visited_array = vl->mass;
        vl_type visited_array_tag = vl->curV;

        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> top_candidates;
        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidate_set;

        dist_t lowerBound;
        if (bare_bone_search ||
            (!isMarkedDeleted(ep_id, version) && ((!isIdAllowed) || (*isIdAllowed)(getExternalLabel(ep_id))))) {
            char* ep_data = getDataByInternalId(ep_id, version);
            dist_t dist = fstdistfunc_(data_point, ep_data, dist_func_param_);
            lowerBound = dist;
            top_candidates.emplace(dist, ep_id);
            if (!bare_bone_search && stop_condition) {
                stop_condition->add_point_to_result(getExternalLabel(ep_id), ep_data, dist);
            }
            candidate_set.emplace(-dist, ep_id);
        } else {
            lowerBound = std::numeric_limits<dist_t>::max();
            candidate_set.emplace(-lowerBound, ep_id);
        }

        visited_array[ep_id] = visited_array_tag;

        while (!candidate_set.empty()) {
            std::pair<dist_t, tableint> current_node_pair = candidate_set.top();
            dist_t candidate_dist = -current_node_pair.first;

            bool flag_stop_search;
            if (bare_bone_search) {
                flag_stop_search = candidate_dist > lowerBound;
            } else {
                if (stop_condition) {
                    flag_stop_search = stop_condition->should_stop_search(candidate_dist, lowerBound);
                } else {
                    flag_stop_search = candidate_dist > lowerBound && top_candidates.size() == ef;
                }
            }
            if (flag_stop_search) {
                break;
            }
            candidate_set.pop();

            tableint current_node_id = current_node_pair.second;
            {
                std::shared_lock<std::shared_mutex> lock(link_list_locks_[current_node_id]);
                int *data = (int *) get_linklist0_version(current_node_id, version);

                if (!data) {
                    top_candidates = {};
                    *status = QueryStatus::ExpiredVersion;
                    visited_list_pool_->releaseVisitedList(vl);
                    return top_candidates;
                }

                size_t size = getListCount((linklistsizeint*)data);
#if HNSW_ENABLE_METRICS
                metric_hops++;
                metric_distance_computations+=size;
#endif

#ifdef USE_SSE
                _mm_prefetch((char *) (visited_array + *(data + 1)), _MM_HINT_T0);
                _mm_prefetch((char *) (visited_array + *(data + 1) + 64), _MM_HINT_T0);
                prefetchDataByInternalId(*(data + 1), version);
                _mm_prefetch((char *) (data + 2), _MM_HINT_T0);
#endif

                for (size_t j = 1; j <= size; j++) {
                    int candidate_id = *(data + j);
#ifdef USE_SSE
                    if (j < size) {
                        _mm_prefetch((char *) (visited_array + *(data + j + 1)), _MM_HINT_T0);
                        prefetchDataByInternalId(*(data + j + 1), version);
                    }
#endif
                    if (!(visited_array[candidate_id] == visited_array_tag)) {
                        visited_array[candidate_id] = visited_array_tag;

                        char *currObj1 = (getDataByInternalId(candidate_id, version));
                        dist_t dist = fstdistfunc_(data_point, currObj1, dist_func_param_);

                        bool flag_consider_candidate;
                        if (!bare_bone_search && stop_condition) {
                            flag_consider_candidate = stop_condition->should_consider_candidate(dist, lowerBound);
                        } else {
                            flag_consider_candidate = top_candidates.size() < ef || lowerBound > dist;
                        }

                        if (flag_consider_candidate) {
                            candidate_set.emplace(-dist, candidate_id);
#ifdef USE_SSE
                            prefetchDataByInternalId(candidate_set.top().second, version);
#endif

                            if (bare_bone_search ||
                                (!isMarkedDeleted(candidate_id, version) && ((!isIdAllowed) || (*isIdAllowed)(getExternalLabel(candidate_id))))) {
                                top_candidates.emplace(dist, candidate_id);
                                if (!bare_bone_search && stop_condition) {
                                    stop_condition->add_point_to_result(getExternalLabel(candidate_id), currObj1, dist);
                                }
                            }

                            bool flag_remove_extra = false;
                            if (!bare_bone_search && stop_condition) {
                                flag_remove_extra = stop_condition->should_remove_extra();
                            } else {
                                flag_remove_extra = top_candidates.size() > ef;
                            }
                            while (flag_remove_extra) {
                                tableint id = top_candidates.top().second;
                                top_candidates.pop();
                                if (!bare_bone_search && stop_condition) {
                                    stop_condition->remove_point_from_result(getExternalLabel(id), getDataByInternalId(id, version), dist);
                                    flag_remove_extra = stop_condition->should_remove_extra();
                                } else {
                                    flag_remove_extra = top_candidates.size() > ef;
                                }
                            }

                            if (!top_candidates.empty())
                                lowerBound = top_candidates.top().first;
                        }
                    }
                }
            } // end shared_lock block
        }

        visited_list_pool_->releaseVisitedList(vl);
        return top_candidates;
    }


    void getNeighborsByHeuristic2(
        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> &top_candidates,
        const size_t M,
        size_t version = 0) {
        if (top_candidates.size() < M) {
            return;
        }

        std::priority_queue<std::pair<dist_t, tableint>> queue_closest;
        std::vector<std::pair<dist_t, tableint>> return_list;
        while (top_candidates.size() > 0) {
            queue_closest.emplace(-top_candidates.top().first, top_candidates.top().second);
            top_candidates.pop();
        }

        while (queue_closest.size()) {
            if (return_list.size() >= M)
                break;
            std::pair<dist_t, tableint> curent_pair = queue_closest.top();
            dist_t dist_to_query = -curent_pair.first;
            queue_closest.pop();
            bool good = true;

            for (std::pair<dist_t, tableint> second_pair : return_list) {
                dist_t curdist =
                        fstdistfunc_(getDataByInternalId(second_pair.second, version),
                                        getDataByInternalId(curent_pair.second, version),
                                        dist_func_param_);
                if (curdist < dist_to_query) {
                    good = false;
                    break;
                }
            }
            if (good) {
                return_list.push_back(curent_pair);
            }
        }

        for (std::pair<dist_t, tableint> curent_pair : return_list) {
            top_candidates.emplace(-curent_pair.first, curent_pair.second);
        }
    }


    linklistsizeint *get_linklist0(tableint internal_id) const {
        return (linklistsizeint *) (data_level0_memory_ + internal_id * size_data_per_element_ + offsetLevel0_);
    }


    linklistsizeint *get_linklist0(tableint internal_id, char *data_level0_memory_) const {
        return (linklistsizeint *) (data_level0_memory_ + internal_id * size_data_per_element_ + offsetLevel0_);
    }


    linklistsizeint *get_linklist(tableint internal_id, int level) const {
        return (linklistsizeint *) (linkLists_[internal_id] + (level - 1) * size_links_per_element_);
    }


    linklistsizeint *get_linklist_at_level(tableint internal_id, int level) const {
        return level == 0 ? get_linklist0(internal_id) : get_linklist(internal_id, level);
    }


    // ========================================================================
    // UPPER LEVELS, THE MOST RECENT LIST IN PLACE AND A LOCAL HISTORY PER LEVEL
    // Same design as level 0, without the vector
    // ========================================================================

    // Get base pointer for an upper level
    inline char* get_upper_level_base(tableint internal_id, int level) const {
        return linkLists_[internal_id] + (level - 1) * size_links_per_element_;
    }

    // ---- Slot 0 accessors for upper levels ----

    inline char* get_upper_slot0(tableint internal_id, int level) const {
        return get_upper_level_base(internal_id, level) + offset_upper_slot0_;
    }

    inline version_t get_upper_slot0_version(tableint internal_id, int level) const {
        return *((version_t*)get_upper_slot0(internal_id, level));
    }

    inline void set_upper_slot0_version(tableint internal_id, int level, version_t version) const {
        *((version_t*)get_upper_slot0(internal_id, level)) = version;
    }

    inline linklistsizeint get_upper_slot0_adj_size(tableint internal_id, int level) const {
        return get_entry_adj_size(get_upper_slot0(internal_id, level));
    }

    inline void set_upper_slot0_adj_size(tableint internal_id, int level, linklistsizeint size) const {
        *((linklistsizeint*)(get_upper_slot0(internal_id, level) + sizeof(version_t))) = size;
    }

    inline tableint* get_upper_slot0_adj_list(tableint internal_id, int level) const {
        return (tableint*)(get_upper_slot0(internal_id, level) + size_version_header_);
    }

    // ---- Local history for upper levels, allocated like level 0 ----

    // Address of the history pointer in the node layout
    inline HistoricalList** get_upper_historical_list_slot_ptr(tableint internal_id, int level) const {
        return (HistoricalList**)(get_upper_level_base(internal_id, level) + offset_upper_historical_list_ptr_);
    }

    // Upper level local history, or nullptr before the first retained reverse delta
    inline HistoricalList* get_upper_historical_list(tableint internal_id, int level) const {
        return *get_upper_historical_list_slot_ptr(internal_id, level);
    }

    // The caller holds the node's exclusive latch until its new state is published.
    inline HistoricalList* ensure_upper_historical_list(tableint internal_id, int level) {
        HistoricalList** slot = get_upper_historical_list_slot_ptr(internal_id, level);
        if (*slot == nullptr) *slot = allocate_history();
        return *slot;
    }

    inline adjlist_slot_t get_upper_historical_count(tableint internal_id, int level) const {
        HistoricalList* history = get_upper_historical_list(internal_id, level);
        return history == nullptr ? 0 : history->count;
    }

    inline bool is_upper_historical_full(tableint internal_id, int level) const {
        return get_upper_historical_count(internal_id, level) >= HISTORICAL_SLOTS;
    }

    // ---- Version lookup for upper levels, as at level 0 ----

    // Upper level adjacency list for a queried version.
    // Same contract as find_ring_buffer_entry, for an upper level's local history.
    // An earlier list is reconstructed from reverse deltas into the per-thread decode buffer.
    // Returns nullptr when the list the queried version needs isn't retained.
    inline char* find_ring_buffer_entry_higher(tableint internal_id, int level, version_t query_version) const {
        if (query_version >= get_upper_slot0_version(internal_id, level)) return get_upper_slot0(internal_id, level);
        return reconstruct_history(get_upper_slot0(internal_id, level),
                                   get_upper_historical_list(internal_id, level), query_version);
    }

    linklistsizeint* get_linklist0_version(tableint internal_id, size_t version) const {
        char* entry = find_ring_buffer_entry(internal_id, version);
        if (!entry) {
            return nullptr;
        }
        return (linklistsizeint*)(entry + sizeof(version_t));
    }

    // Get adjacency list for a specific version at higher levels
    linklistsizeint* get_linklist_version(tableint internal_id, int level, size_t version) const {
        char* entry = find_ring_buffer_entry_higher(internal_id, level, version);
        if (!entry) {
            return nullptr;
        }
        return (linklistsizeint*)(entry + sizeof(version_t));
    }

    // Get adjacency list for a specific version at any level
    linklistsizeint* get_linklist_at_level_version(tableint internal_id, int level, size_t version) const {
        return level == 0 ? get_linklist0_version(internal_id, version) :
                           get_linklist_version(internal_id, level, version);
    }

    // Preparation encodes the preceding state against the complete incoming adjacency and reserves
    // its storage before eviction or slot 0 publication. The caller publishes that same adjacency,
    // then commit copies the prepared record without allocating. The exclusive node latch covers both.
    struct PendingEviction {
        bool valid;  // False when there is no prepared record to commit
        bool is_upper;  // True for levels above 0
        int level;
        HistoricalList* history;  // Reserved history, which commit expects *history_owner to still name
        HistoricalList** history_owner;  // History pointer in the node layout
        version_t old_version;  // Version ID of the preceding adjacency state
        linklistsizeint old_size;  // Older length of the preceding state
        tableint* old_adj;  // Points into the per-thread encode buffer
        std::unique_ptr<char, decltype(&free)> staging{nullptr, free};  // Encoded reverse delta record
        size_t record_size;  // Encoded size of staging
    };

    // Evict the oldest record when history is full. The minimum valid version first advances to the
    // next oldest retained state, which is the state being archived when only one record remains
    void evict_oldest_history(HistoricalList* history, version_t slot0_version) {
        if (history->count < HISTORICAL_SLOTS) return;
        const version_t next_oldest_version = history->count == 1 ? slot0_version :
            get_entry_version(history_record(history, history->count - 2));
        advanceMinimumValidVersion(next_oldest_version);
        remove_oldest_record(history);
    }

    // Description:
    //   Prepare one node level to replace its slot 0 version with new_version.
    //   When history is enabled, copy the most recent adjacency list into the encode buffer, encode it against
    //   the complete incoming adjacency into staging and reserve history storage for that record.
    //   Only then evict the oldest record if history is full, raising the minimum valid version.
    //   Without history, raise the minimum valid version to new_version instead.
    //
    // Inputs:
    //   internal_id: Node whose state is advancing
    //   level: Graph level containing the state, with level 0 selecting the base level
    //   new_version: Newer version ID that will replace the slot 0 version
    //   incoming_adj, incoming_size: Complete ordered adjacency the caller will publish
    //
    // Returns:
    //   Pending record needed by commit_eviction
    //   valid is false when history is disabled
    //
    // Assumptions:
    //   The caller holds the exclusive node latch through adjacency publication and commit.
    //
    // Side effects and caller notes:
    //   Every allocation happens before eviction, so a failure throws with history, the minimum
    //   valid version and slot 0 unchanged.
    //   Removing the sole retained record resets the packed history to empty.
    //   Updates the slot 0 version without changing its adjacency list.
    //   The caller should publish the supplied incoming adjacency and then call commit_eviction.
    //   No potentially throwing work may follow preparation before publication and commit.
    PendingEviction prepare_history_eviction(tableint internal_id, int level, version_t new_version,
                                             const tableint* incoming_adj, linklistsizeint incoming_size) {
        PendingEviction p{};
        p.is_upper = level != 0;
        p.level = level;
        char* slot0 = p.is_upper ? get_upper_slot0(internal_id, level) : get_slot0(internal_id);
        if constexpr (HISTORICAL_SLOTS > 0) {
            p.history_owner = p.is_upper ? get_upper_historical_list_slot_ptr(internal_id, level) :
                                             get_historical_list_slot_ptr(internal_id);
            p.old_version = get_entry_version(slot0);
            p.old_size = get_entry_adj_size(slot0);
            p.old_adj = get_encode_scratch();
            if (p.old_size > 0) {
                memcpy(p.old_adj, get_entry_adj_list(slot0), (size_t)p.old_size * sizeof(tableint));
            }
            // Secure both the encoded record and its destination before discarding retained state
            const size_t staging_size = size_version_header_ + sizeof(uint8_t) + (size_t)p.old_size * DELTA_OP_SIZE;
            p.staging.reset((char*)malloc(staging_size));
            if (p.staging == nullptr)
                throw std::runtime_error("Not enough memory: history preparation staging alloc failed");
            p.record_size = encode_delta_slot(p.staging.get(), p.old_version, p.old_adj, p.old_size,
                                              incoming_adj, incoming_size);
            if (*p.history_owner == nullptr) {
                *p.history_owner = allocate_history(p.record_size);
            } else {
                const size_t next_count = std::min(size_t(HISTORICAL_SLOTS), size_t((*p.history_owner)->count) + 1);
                reserve_history(p.history_owner, next_count, p.record_size);
            }
            p.history = *p.history_owner;
            evict_oldest_history(p.history, p.old_version);
            p.valid = true;
        } else {
            advanceMinimumValidVersion(new_version);
        }
        if (p.is_upper) set_upper_slot0_version(internal_id, level, new_version);
        else set_slot0_version(internal_id, new_version);
        return p;
    }

    // Level 0 form of prepare_history_eviction
    PendingEviction prepare_level0_eviction(tableint internal_id, version_t new_version,
                                            const tableint* incoming_adj, linklistsizeint incoming_size) {
        return prepare_history_eviction(internal_id, 0, new_version, incoming_adj, incoming_size);
    }

    // Upper level form of prepare_history_eviction
    PendingEviction prepare_upper_eviction(tableint internal_id, int level, version_t new_version,
                                           const tableint* incoming_adj, linklistsizeint incoming_size) {
        return prepare_history_eviction(internal_id, level, new_version, incoming_adj, incoming_size);
    }

    // Archive the prepared record into its reserved storage, without allocating, after the caller
    // publishes the incoming adjacency to slot 0
    void commit_eviction(const PendingEviction& p) {
        if (!p.valid) return;
        HistoricalList* history = *p.history_owner;
        assert(history == p.history);
        assert(history->count < history->capacity);
        assert(size_t(history->used) + p.record_size <= history->arena_capacity);
        set_history_offset(history, history_position(history, history->count), history->used);
        memcpy(history_arena(history) + history->used, p.staging.get(), p.record_size);
        history->used += p.record_size;
        ++history->count;
    }

    // Description:
    //   Repair a delta within one version. Replace the newest reverse delta when the slot 0 adjacency
    //   list changes again at the same version.
    //   Reconstruct the preceding adjacency list, then encode it against the incoming adjacency list
    //   without adding a reverse delta. The local history remains unchanged when there is no retained delta to replace.
    //
    // Inputs:
    //   internal_id: Node whose newest reverse delta is replaced
    //   level: Graph level containing the adjacency list, with level 0 selecting the base layer
    //   current_adj: Complete ordered adjacency list currently stored in slot 0
    //   current_size: Logical size of current_adj
    //   incoming_adj: Complete ordered adjacency list the caller will publish
    //   incoming_size: Logical size of incoming_adj
    //
    // Side effects and caller notes:
    //   The caller should confirm the same slot 0 version and an ordered adjacency change before calling.
    //   The caller should hold the exclusive node latch until incoming_adj is published.
    //   Replaces the newest record in the history buffer, which can compact or reallocate the history,
    //   without changing slot 0, stored versions or the history count.
    //   Missing metadata or allocation failure throws before the replacement is published.
    void update_delta_for_same_version(tableint internal_id, int level, const tableint* current_adj, linklistsizeint current_size,
        const tableint* incoming_adj, linklistsizeint incoming_size) {
        // With HISTORICAL_SLOTS 0 nothing is retained, and the caller writes the incoming list directly.
        if (HISTORICAL_SLOTS == 0) {
            return;
        }

        const bool is_upper = level != 0;
        HistoricalList* history = is_upper ? get_upper_historical_list(internal_id, level)
                                           : get_historical_list(internal_id);
        if (history == nullptr || history->count == 0) return;
        char* old_delta = history_record(history, 0);
        if (old_delta == nullptr) {
            throw std::runtime_error("Historical list is missing its most recent delta");
        }

        // Copy the shared portion of the current adjacency list into the per-thread encode buffer. Reverse delta
        // operations restore changed positions and any longer tail from the preceding adjacency list.
        version_t preceding_version = get_entry_version(old_delta);
        linklistsizeint preceding_size = get_entry_adj_size(old_delta);
        tableint* preceding_adj = get_encode_scratch();
        linklistsizeint shared_size = std::min(current_size, preceding_size);
        if (shared_size > 0) {
            memcpy(preceding_adj, current_adj, (size_t)shared_size * sizeof(tableint));
        }

        // Restore the preceding list by applying the newest delta
        apply_reverse_delta(old_delta, preceding_adj);

        // The exact encoded size is not known until the two adjacency lists are compared. Encode
        // into worst case staging first, allowing one operation for every preceding position.
        size_t staging_size = size_version_header_ + sizeof(uint8_t) + (size_t)preceding_size * DELTA_OP_SIZE;
        char* staging = (char*)malloc(staging_size);
        if (staging == nullptr) {
            throw std::runtime_error("Not enough memory: same version delta staging alloc failed");
        }
        size_t replacement_size = encode_delta_slot(staging, preceding_version, preceding_adj, preceding_size,
                                                    incoming_adj, incoming_size);

        // Reserve room for the replacement before overwriting the newest record. If staging or the
        // reservation fails, the existing reverse delta and slot 0 adjacency list remain untouched
        HistoricalList** owner = is_upper ? get_upper_historical_list_slot_ptr(internal_id, level) :
                                             get_historical_list_slot_ptr(internal_id);
        try {
            replace_history_record(owner, staging, replacement_size);
        } catch (...) {
            free(staging);
            throw;
        }
        free(staging);
    }

    // Initialize slot 0 and leave history unallocated until the first retained reverse delta
    void init_ring_buffer(tableint internal_id, version_t initial_version = 0) {
        set_slot0_version(internal_id, initial_version);
        set_slot0_adj_size(internal_id, 0);  // Empty adjacency list initially
        // Vector data is set by caller (addPoint)
        // The caller's memset leaves the history pointer null
    }

    // Initialize upper slot 0 records while leaving history unallocated
    void init_ring_buffer_higher_levels(tableint internal_id, int max_level, version_t initial_version = 0) {
        for (int level = 1; level <= max_level; level++) {
            set_upper_slot0_version(internal_id, level, initial_version);
            set_upper_slot0_adj_size(internal_id, level, 0);
        }
    }

    // Archive an upper level's current adjacency and advance its slot 0 version to new_version.
    // The adjacency list itself is unchanged, so the archived reverse delta has no operations
    void add_upper_level_version(tableint internal_id, int level, version_t new_version) {
        version_t current_version = get_upper_slot0_version(internal_id, level);

        if (new_version <= current_version) {
            return;  // Not a newer version
        }

        char* slot0 = get_upper_slot0(internal_id, level);
        const linklistsizeint cur_size = get_entry_adj_size(slot0);
        PendingEviction pending = prepare_upper_eviction(
            internal_id, level, new_version, get_entry_adj_list(slot0), cur_size);
        commit_eviction(pending);
    }

    // Description:
    //   Select a new node's neighbors at one graph level.
    //
    // Inputs:
    //   data_point: Vector associated with cur_c and currently unused by this function
    //   cur_c: Internal ID of the new node
    //   top_candidates: Candidate queue consumed by this function
    //   level: Graph level where connections are made
    //   version: Version ID used for adjacency lookup and publication
    //
    // Returns:
    //   Internal ID of the closest selected neighbor for traversal at the next lower level
    //
    // Assumptions:
    //   cur_c is initialized with blank adjacency at level, and the caller holds its exclusive node
    //   latch. top_candidates contains at least one valid established node at level and excludes cur_c.
    //
    // Side effects and caller notes:
    //   Publishes cur_c's adjacency and reciprocal neighbor updates, may archive preceding neighbor
    //   state, and acquires selected neighbor latches.
    tableint mutuallyConnectNewElement(
        const void *data_point,
        tableint cur_c,
        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> &top_candidates,
        int level,
        size_t version = 0) {

        // Select cur_c's neighbors for this level, copy them into adjacency list ordered by distance,
        // and keep the closest one as the traversal entry point for the next level
        size_t Mcurmax = level ? maxM_ : maxM0_;
        getNeighborsByHeuristic2(top_candidates, M_, version);
        if (top_candidates.size() > M_)
            throw std::runtime_error("Should be not be more than M_ candidates returned by the heuristic");

        std::vector<tableint> selectedNeighbors;
        selectedNeighbors.reserve(M_);
        while (top_candidates.size() > 0) {
            selectedNeighbors.push_back(top_candidates.top().second);
            top_candidates.pop();
        }

        tableint next_closest_entry_point = selectedNeighbors.back();

        // Store the selected adjacency list on the caller-latched blank physical node.
        {
            linklistsizeint *ll_cur;
            if (level == 0)
                ll_cur = get_linklist0_version(cur_c, version);
            else
                ll_cur = get_linklist_version(cur_c, level, version);

            if (getListCount(ll_cur) != 0) {
                throw std::runtime_error("The newly inserted element should have blank link list");
            }
            setListCount(ll_cur, selectedNeighbors.size());
            tableint *data = (tableint *) (ll_cur + 1);
            for (size_t idx = 0; idx < selectedNeighbors.size(); idx++) {
                if (data[idx])
                    throw std::runtime_error("Possible memory corruption");
                if (level > element_levels_[selectedNeighbors[idx]])
                    throw std::runtime_error("Trying to make a link on a non-existent level");

                data[idx] = selectedNeighbors[idx];
            }
        }

        // Build and publish each reciprocal adjacency list while holding that neighbor's latch.
        for (size_t idx = 0; idx < selectedNeighbors.size(); idx++) {
            std::unique_lock<std::shared_mutex> lock(link_list_locks_[selectedNeighbors[idx]]);

            // Compare the insertion version with the version in slot0. An equal version continues
            // the current batch, a greater version starts a new version when the adjacency list is published,
            // and a lower version is not supported.
            char* slot0 = (level == 0) ? get_slot0(selectedNeighbors[idx]) : get_upper_slot0(selectedNeighbors[idx], level);
            version_t slot0_version = get_entry_version(slot0);
            if (version < slot0_version) {
                // Ideally this case should be prevented before hitting this error
                throw std::runtime_error("Inserting into an older historical version is not supported");
            }
            bool version_exists = version == slot0_version;

            linklistsizeint *ll_other = (linklistsizeint*)(slot0 + sizeof(version_t));

            // Validate the stored adjacency list and build the complete incoming adjacency list in
            // owned memory. Append the new internal ID when there is room, or let the heuristic
            // select the bounded list when full.
            size_t sz_link_list_other = getListCount(ll_other);

            if (sz_link_list_other > Mcurmax)
                throw std::runtime_error("Bad value of sz_link_list_other");
            if (selectedNeighbors[idx] == cur_c)
                throw std::runtime_error("Trying to connect an element to itself");
            if (level > element_levels_[selectedNeighbors[idx]])
                throw std::runtime_error("Trying to make a link on a non-existent level");

            tableint *data = (tableint *) (ll_other + 1);
            std::vector<tableint> incoming_adj(data, data + sz_link_list_other);

            if (sz_link_list_other < Mcurmax) {
                incoming_adj.push_back(cur_c);
            } else {
                dist_t d_max = fstdistfunc_(getDataByInternalId(cur_c, version), getDataByInternalId(selectedNeighbors[idx], version),
                                            dist_func_param_);
                // Heuristic:
                std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidates;
                candidates.emplace(d_max, cur_c);

                for (size_t j = 0; j < sz_link_list_other; j++) {
                    candidates.emplace(
                            fstdistfunc_(getDataByInternalId(data[j], version), getDataByInternalId(selectedNeighbors[idx], version),
                                            dist_func_param_), data[j]);
                }

                getNeighborsByHeuristic2(candidates, Mcurmax, version);

                int indx = 0;
                while (candidates.size() > 0) {
                    incoming_adj[indx] = candidates.top().second;
                    candidates.pop();
                    indx++;
                }
                incoming_adj.resize(indx);
            }

            // Compare the complete ordered incoming adjacency list before touching stored state.
            bool adjacency_changed = incoming_adj.size() != sz_link_list_other;
            for (size_t j = 0; j < incoming_adj.size() && !adjacency_changed; j++) {
                adjacency_changed = incoming_adj[j] != data[j];
            }

            // When a neighbor advances to a newer version, create one reverse delta for its old adjacency list.
            // Later changes at the same version repair that delta instead of adding another one.
            PendingEviction pending{};
            pending.valid = false;

            if (version > 0 && !version_exists) {
                pending = (level == 0)
                    ? prepare_level0_eviction(selectedNeighbors[idx], version, incoming_adj.data(), incoming_adj.size())
                    : prepare_upper_eviction(selectedNeighbors[idx], level, version, incoming_adj.data(), incoming_adj.size());
            }

            if (!adjacency_changed) {
                if (pending.valid) {
                    commit_eviction(pending);
                }
                continue;
            }

            if (version > 0 && version_exists) {
                update_delta_for_same_version(selectedNeighbors[idx], level, data, (linklistsizeint)sz_link_list_other,
                                              incoming_adj.data(), (linklistsizeint)incoming_adj.size());
            }

            if (!incoming_adj.empty()) {
                memcpy(ll_other + 1, incoming_adj.data(), incoming_adj.size() * sizeof(tableint));
            }
            setListCount(ll_other, incoming_adj.size());

            if (pending.valid) {
                commit_eviction(pending);
            }
        }

        return next_closest_entry_point;
    }


    void resizeIndex(size_t new_max_elements) {
        if (new_max_elements < cur_element_count)
            throw std::runtime_error("Cannot resize, max element is less than the current number of elements");

        visited_list_pool_.reset(new VisitedListPool(1, new_max_elements));

        element_levels_.resize(new_max_elements);

        std::vector<std::shared_mutex>(new_max_elements).swap(link_list_locks_);

        // Reallocate base layer
        char * data_level0_memory_new = (char *) realloc(data_level0_memory_, new_max_elements * size_data_per_element_);
        if (data_level0_memory_new == nullptr)
            throw std::runtime_error("Not enough memory: resizeIndex failed to allocate base layer");
        data_level0_memory_ = data_level0_memory_new;

        // Reallocate all other layers
        char ** linkLists_new = (char **) realloc(linkLists_, sizeof(void *) * new_max_elements);
        if (linkLists_new == nullptr)
            throw std::runtime_error("Not enough memory: resizeIndex failed to allocate other layers");
        linkLists_ = linkLists_new;

        max_elements_ = new_max_elements;
    }

    // Description:
    //   Calculate the number of bytes saveIndex would write for the current index.
    //   Includes graph data, adjacency history, entry point history, and minimum valid version.
    //
    // Returns:
    //   Number of bytes saveIndex would write for the current state
    //
    // Caller notes:
    //   The index must not be modified while its saved size is calculated.
    size_t indexFileSize() const {
        size_t size = 0;

        // Count the graph settings needed to rebuild the same memory layout
        size += sizeof(offsetLevel0_);
        size += sizeof(max_elements_);
        size += sizeof(cur_element_count);
        size += sizeof(size_data_per_element_);
        size += sizeof(label_offset_);
        size += sizeof(offsetData_);
        size += sizeof(maxlevel_);
        size += sizeof(enterpoint_node_);

        // Count the most recent entry point version and each active historical entry point
        size += sizeof(enterpoint_version_);
        size += sizeof(historical_entry_point_count_);
        for (adjlist_slot_t i = 0; i < historical_entry_point_count_; i++) {
            size += sizeof(historical_entry_points_[i].version);
            size += sizeof(historical_entry_points_[i].node);
        }

        // Count the earliest graph version that strict queries can enter
        size += sizeof(version_t);
        size += sizeof(maxM_);
        size += sizeof(maxM0_);
        size += sizeof(M_);
        size += sizeof(mult_);
        size += sizeof(ef_construction_);

        // Count the current level 0 state stored directly with every node
        size += cur_element_count * size_data_per_element_;

        // Count retained level 0 adjacency history for every node. Each node level saves one presence
        // flag, and present history adds its head and tail bytes, one flag per saved ring slot and a
        // uint32_t size before each delta encoded record
        for (size_t i = 0; i < cur_element_count; i++) {
            size += sizeof(unsigned char);
            HistoricalList* ring = get_historical_list(i);
            if (ring != nullptr) {
                if (HISTORICAL_SLOTS == 0 || ring->count > HISTORICAL_SLOTS) {
                    throw std::runtime_error("Invalid historical list while calculating saved size");
                }
                size += 2 * sizeof(adjlist_slot_t);  // head + tail
                size += HISTORICAL_SLOTS * sizeof(unsigned char);
                for (size_t s = 0; s < ring->count; s++) {
                    size += sizeof(uint32_t);  // record size prefix
                    size += delta_slot_size(history_record(ring, s));
                }
            }
        }

        // Count every upper level and the retained adjacency history attached to it
        for (size_t i = 0; i < cur_element_count; i++) {
            unsigned int linkListSize = element_levels_[i] > 0 ? size_links_per_element_ * element_levels_[i] : 0;
            size += sizeof(linkListSize);
            size += linkListSize;
            for (int lvl = 1; lvl <= element_levels_[i]; lvl++) {
                size += sizeof(unsigned char);
                HistoricalList* ring = get_upper_historical_list(i, lvl);
                if (ring != nullptr) {
                    if (HISTORICAL_SLOTS == 0 || ring->count > HISTORICAL_SLOTS) {
                        throw std::runtime_error("Invalid historical list while calculating saved size");
                    }
                    size += 2 * sizeof(adjlist_slot_t);
                    size += HISTORICAL_SLOTS * sizeof(unsigned char);
                    for (size_t s = 0; s < ring->count; s++) {
                        size += sizeof(uint32_t);
                        size += delta_slot_size(history_record(ring, s));
                    }
                }
            }
        }
        return size;
    }

    // Description:
    //   Write the current graph and retained history directly to one binary file.
    //   Preserves graph data, adjacency history, entry point history, and minimum valid version.
    //
    // Inputs:
    //   location: Path of the index file to write
    //
    // Side effects and caller notes:
    //   Truncates an existing file at location and writes directly to it.
    //   No graph operations, including searches, may run while the index is being saved
    //   because this function reads the packed node storage directly.
    //   The strict or relaxed query setting isn't stored.
    //   Stream open and write failures aren't currently reported by this function.
    void saveIndex(const std::string &location) {
        std::ofstream output(location, std::ios::binary);
        std::streampos position;

        // Write the graph settings in the same order loadIndex reads them
        writeBinaryPOD(output, offsetLevel0_);
        writeBinaryPOD(output, max_elements_);
        writeBinaryPOD(output, cur_element_count);
        writeBinaryPOD(output, size_data_per_element_);
        writeBinaryPOD(output, label_offset_);
        writeBinaryPOD(output, offsetData_);
        writeBinaryPOD(output, maxlevel_);
        writeBinaryPOD(output, enterpoint_node_);

        // Keep the most recent and historical entry points together in the saved settings
        writeBinaryPOD(output, enterpoint_version_);
        writeBinaryPOD(output, historical_entry_point_count_);
        for (adjlist_slot_t i = 0; i < historical_entry_point_count_; i++) {
            writeBinaryPOD(output, historical_entry_points_[i].version);
            writeBinaryPOD(output, historical_entry_points_[i].node);
        }

        // Keep the minimum valid version with the graph state that established it
        version_t minimum_valid_version = minimum_valid_version_;
        writeBinaryPOD(output, minimum_valid_version);

        writeBinaryPOD(output, maxM_);

        writeBinaryPOD(output, maxM0_);
        writeBinaryPOD(output, M_);
        writeBinaryPOD(output, mult_);
        writeBinaryPOD(output, ef_construction_);

        // Save level 0 data. Its history pointers hold heap addresses that loadIndex zeroes before use
        output.write(data_level0_memory_, cur_element_count * size_data_per_element_);

        // Save one node level's retained history in the saved ring format, with records normalized
        // into oldest-first positions. Each node level writes a presence flag. Present history adds its
        // head and tail bytes, then one flag per ring slot and [uint32_t size][record bytes] for each
        // occupied slot
        const auto save_history = [this, &output](HistoricalList* ring) {
            unsigned char flag = (ring != nullptr) ? 1 : 0;
            writeBinaryPOD(output, flag);
            if (!flag) return;
            if (HISTORICAL_SLOTS == 0 || ring->count > HISTORICAL_SLOTS) {
                throw std::runtime_error("Invalid historical list while saving");
            }
            std::array<char*, HISTORICAL_SLOTS> slot_ptrs{};
            for (size_t s = 0; s < ring->count; s++) {
                slot_ptrs[ring->count - 1 - s] = history_record(ring, s);
            }
            adjlist_slot_t head = ring->count == 0 ? EMPTY_HEAD : 0;
            adjlist_slot_t tail = ring->count == HISTORICAL_SLOTS ? 0 : ring->count;
            writeBinaryPOD(output, head);
            writeBinaryPOD(output, tail);
            for (adjlist_slot_t s = 0; s < HISTORICAL_SLOTS; s++) {
                unsigned char sflag = (slot_ptrs[s] != nullptr) ? 1 : 0;
                writeBinaryPOD(output, sflag);
                if (sflag) {
                    uint32_t sz = (uint32_t)delta_slot_size(slot_ptrs[s]);
                    writeBinaryPOD(output, sz);
                    output.write(slot_ptrs[s], sz);
                }
            }
        };

        // Save each node's retained level 0 history
        for (size_t i = 0; i < cur_element_count; i++) {
            save_history(get_historical_list(i));
        }

        // Save each node's upper levels followed by the retained adjacency history for each level
        for (size_t i = 0; i < cur_element_count; i++) {
            unsigned int linkListSize = element_levels_[i] > 0 ? size_links_per_element_ * element_levels_[i] : 0;
            writeBinaryPOD(output, linkListSize);
            if (linkListSize)
                output.write(linkLists_[i], linkListSize);
            for (int lvl = 1; lvl <= element_levels_[i]; lvl++) {
                save_history(get_upper_historical_list(i, lvl));
            }
        }
        output.close();
    }


    // Description:
    //   Replace the current index with an index previously written by saveIndex.
    //   Restores graph data, adjacency history, entry point history, and minimum valid version.
    //   Leaves the application's strict or relaxed query setting unchanged.
    //
    // Inputs:
    //   location: Path of the index file to read
    //   s: Vector space compatible with the saved vector layout and distance type
    //   max_elements_i: Requested capacity, with values below the loaded node count using the saved capacity
    //
    // Side effects and caller notes:
    //   Clears the current index before the complete file is read and allocates replacement storage.
    //   A later failure can leave the index cleared or partially loaded.
    //   File completeness isn't currently validated.
    //   The saved index must use the current binary layout and retention configuration.
    void loadIndex(const std::string &location, SpaceInterface<dist_t> *s, size_t max_elements_i = 0) {
        std::ifstream input(location, std::ios::binary);

        if (!input.is_open())
            throw std::runtime_error("Cannot open file");

        clear();
        // get file size:
        input.seekg(0, input.end);
        std::streampos total_filesize = input.tellg();
        input.seekg(0, input.beg);

        // Read the saved graph limits before allocating any node storage
        readBinaryPOD(input, offsetLevel0_);
        readBinaryPOD(input, max_elements_);
        readBinaryPOD(input, cur_element_count);

        // Use the requested capacity when it can hold the graph or keep the saved capacity
        size_t max_elements = max_elements_i;
        if (max_elements < cur_element_count)
            max_elements = max_elements_;
        max_elements_ = max_elements;
        readBinaryPOD(input, size_data_per_element_);
        readBinaryPOD(input, label_offset_);
        readBinaryPOD(input, offsetData_);
        readBinaryPOD(input, maxlevel_);
        readBinaryPOD(input, enterpoint_node_);

        // Restore the most recent and historical entry points before the remaining graph settings
        readBinaryPOD(input, enterpoint_version_);
        readBinaryPOD(input, historical_entry_point_count_);
        for (adjlist_slot_t i = 0; i < historical_entry_point_count_; i++) {
            readBinaryPOD(input, historical_entry_points_[i].version);
            readBinaryPOD(input, historical_entry_points_[i].node);
        }

        // Restore the minimum valid version without changing the application's consistency setting
        version_t minimum_valid_version;
        readBinaryPOD(input, minimum_valid_version);
        minimum_valid_version_ = minimum_valid_version;

        readBinaryPOD(input, maxM_);
        readBinaryPOD(input, maxM0_);
        readBinaryPOD(input, M_);
        readBinaryPOD(input, mult_);
        readBinaryPOD(input, ef_construction_);

        // Rebuild the memory layout using the saved graph settings and supplied vector space
        data_size_ = s->get_data_size();
        fstdistfunc_ = s->get_dist_func();
        dist_func_param_ = s->get_dist_func_param();

        // Recalculate the sizes of the fixed-size node layout and of reconstructed lists
        size_single_linklist0_ = maxM0_ * sizeof(tableint);
        size_single_linklist_ = maxM_ * sizeof(tableint);

        // Slot 0 holds the most recent adjacency list and the vector in place
        size_slot0_ = size_version_header_ + size_single_linklist0_ + data_size_;

        // A reconstructed list holds the header and adjacency list only, since vectors are read from slot 0
        size_historical_slot_ = size_version_header_ + size_single_linklist0_;

        // Offsets within each level-0 inline node block
        offset_slot0_ = 0;
        offsetData_ = offset_slot0_ + size_version_header_ + size_single_linklist0_;
        label_offset_ = size_slot0_;
        offset_historical_list_ptr_ = size_slot0_ + sizeof(labeltype);
        offset_delete_version_ = offset_historical_list_ptr_ + sizeof(char*);

        // The saved index is expected to use this current level 0 node layout
        size_links_level0_ = offset_delete_version_ + sizeof(version_t);

        // Upper levels keep the most recent list in place and allocate history on demand
        size_upper_slot0_ = size_version_header_ + size_single_linklist_;
        size_upper_historical_slot_ = size_upper_slot0_;

        // Offsets within upper-level inline block
        offset_upper_slot0_ = 0;
        offset_upper_historical_list_ptr_ = size_upper_slot0_;

        size_links_per_element_ = size_upper_slot0_ + sizeof(char*);

        // Restore current level 0 node data before rebuilding its retained history
        data_level0_memory_ = (char *) malloc(max_elements * size_data_per_element_);
        if (data_level0_memory_ == nullptr)
            throw std::runtime_error("Not enough memory: loadIndex failed to allocate level0");
        input.read(data_level0_memory_, cur_element_count * size_data_per_element_);

        // Zero the history pointers, which hold addresses from the process that saved the file
        for (size_t i = 0; i < cur_element_count; i++) {
            *get_historical_list_slot_ptr(i) = nullptr;
        }

        // Restore saved local histories, wrapped or normalized, in chronological order
        const auto load_history = [this, &input](tableint internal_id, int level) {
            unsigned char flag = 0;
            readBinaryPOD(input, flag);
            if (!input || flag > 1) {
                throw std::runtime_error("Invalid saved historical presence flag");
            }
            if (flag == 0) return;
            adjlist_slot_t head = 0, tail = 0;
            readBinaryPOD(input, head);
            readBinaryPOD(input, tail);
            if (!input || HISTORICAL_SLOTS == 0 || tail >= HISTORICAL_SLOTS ||
                (head != EMPTY_HEAD && head >= HISTORICAL_SLOTS)) {
                throw std::runtime_error("Invalid saved historical ring indices");
            }
            const size_t count = head == EMPTY_HEAD ? 0 :
                tail > head ? tail - head : HISTORICAL_SLOTS - head + tail;
            const auto physical_slot = [](size_t position) -> size_t {
                if constexpr (HISTORICAL_SLOTS == 0) return 0;
                else return position % HISTORICAL_SLOTS;
            };
            const size_t maximum_degree = level == 0 ? maxM0_ : maxM_;
            const size_t minimum_size = size_version_header_ + sizeof(uint8_t);
            std::array<char*, HISTORICAL_SLOTS> slots{};
            try {
                for (size_t s = 0; s < HISTORICAL_SLOTS; ++s) {
                    unsigned char sflag = 0;
                    readBinaryPOD(input, sflag);
                    const bool expected = count != 0 && physical_slot(s + HISTORICAL_SLOTS - head) < count;
                    if (!input || sflag > 1 || (sflag != 0) != expected) {
                        throw std::runtime_error("Saved historical slots disagree with ring indices");
                    }
                    if (sflag) {
                        uint32_t sz = 0;
                        readBinaryPOD(input, sz);
                        if (!input || sz < minimum_size || sz > minimum_size + maximum_degree * DELTA_OP_SIZE) {
                            throw std::runtime_error("Invalid saved historical delta size");
                        }
                        char* slot = static_cast<char*>(malloc(sz));
                        if (slot == nullptr) throw std::bad_alloc();
                        slots[s] = slot;
                        input.read(slot, sz);
                        if (!input || delta_slot_size(slot) != sz || get_entry_adj_size(slot) > maximum_degree) {
                            throw std::runtime_error("Invalid saved historical delta payload");
                        }
                    }
                }

                version_t previous_version = 0;
                const version_t current_version = level == 0 ? get_slot0_version(internal_id) :
                    get_upper_slot0_version(internal_id, level);
                for (size_t i = 0; i < count; ++i) {
                    char* record = slots[physical_slot(head + i)];
                    const version_t version = get_entry_version(record);
                    if ((i != 0 && version <= previous_version) || version >= current_version) {
                        throw std::runtime_error("Saved historical versions aren't in retained order");
                    }
                    previous_version = version;
                }

                HistoricalList** owner = level == 0 ? get_historical_list_slot_ptr(internal_id) :
                    get_upper_historical_list_slot_ptr(internal_id, level);
                // Preserve explicitly allocated empty history without choosing a buffer size
                if (count == 0) *owner = allocate_history();
                for (size_t i = 0; i < count; ++i) {
                    char* record = slots[physical_slot(head + i)];
                    append_history_record(owner, record, delta_slot_size(record));
                }
                for (char*& record : slots) { free(record); record = nullptr; }
            } catch (...) {
                for (char* record : slots) {
                    free(record);
                }
                throw;
            }
        };

        for (size_t i = 0; i < cur_element_count; i++) {
            load_history(i, 0);
        }

        // Recreate runtime locks and storage used by the loaded upper levels
        std::vector<std::shared_mutex>(max_elements).swap(link_list_locks_);
        std::vector<std::mutex>(MAX_LABEL_OPERATION_LOCKS).swap(label_op_locks_);

        visited_list_pool_.reset(new VisitedListPool(1, max_elements));

        linkLists_ = (char **) malloc(sizeof(void *) * max_elements);
        if (linkLists_ == nullptr)
            throw std::runtime_error("Not enough memory: loadIndex failed to allocate linklists");
        element_levels_ = std::vector<int>(max_elements);
        revSize_ = 1.0 / mult_;
        ef_ = 10;

        // Restore labels, upper levels, and the retained adjacency history at each level
        for (size_t i = 0; i < cur_element_count; i++) {
            label_lookup_[getExternalLabel(i)] = i;
            unsigned int linkListSize;
            readBinaryPOD(input, linkListSize);
            if (linkListSize == 0) {
                element_levels_[i] = 0;
                linkLists_[i] = nullptr;
            } else {
                element_levels_[i] = linkListSize / size_links_per_element_;
                linkLists_[i] = (char *) malloc(linkListSize);
                if (linkLists_[i] == nullptr)
                    throw std::runtime_error("Not enough memory: loadIndex failed to allocate linklist");
                input.read(linkLists_[i], linkListSize);
                // Zero the upper level history pointers and read their local histories
                for (int lvl = 1; lvl <= element_levels_[i]; lvl++) {
                    *get_upper_historical_list_slot_ptr(i, lvl) = nullptr;
                }
            }
            for (int lvl = 1; lvl <= element_levels_[i]; lvl++) {
                load_history(i, lvl);
            }
        }

        // Rebuild deletion tracking from the markers stored with the loaded nodes
        for (size_t i = 0; i < cur_element_count; i++) {
            if (isMarkedDeleted(i)) {
                num_deleted_ += 1;
                if (allow_replace_deleted_) deleted_elements.insert(i);
            }
        }

        input.close();

        return;
    }


    template<typename data_t>
    std::vector<data_t> getDataByLabel(labeltype label) const {
        // lock all operations with element by label
        std::unique_lock <std::mutex> lock_label(getLabelOpMutex(label));
        
        std::unique_lock <std::mutex> lock_table(label_lookup_lock);
        auto search = label_lookup_.find(label);
        if (search == label_lookup_.end() || isMarkedDeleted(search->second)) {
            throw std::runtime_error("Label not found");
        }
        tableint internalId = search->second;
        lock_table.unlock();

        char* data_ptrv = getDataByInternalId(internalId);
        size_t dim = *((size_t *) dist_func_param_);
        std::vector<data_t> data;
        data_t* data_ptr = (data_t*) data_ptrv;
        for (size_t i = 0; i < dim; i++) {
            data.push_back(*data_ptr);
            data_ptr += 1;
        }
        return data;
    }


    // Description:
    //   Public label based deletion entry point for HierarchicalNSW. Resolves an external
    //   label and retires its physical node, which is excluded from results at and after
    //   the supplied retirement version. The node remains available for graph traversal.
    //
    // Inputs:
    //   label: External label of the physical node to mark deleted
    //   delete_version: Retirement version, the first version ID at which the node isn't eligible for results
    //
    // Side effects and caller notes:
    //   Holds a latch for the label to serialize operations and reads its internal ID
    //   from label_lookup_.
    //   Stores the retirement version before publishing the packed delete marker.
    //   Throws std::runtime_error when the label isn't found or the node is already deleted.
    void markDelete(labeltype label, version_t delete_version) {
        // lock all operations with element by label
        std::unique_lock <std::mutex> lock_label(getLabelOpMutex(label));

        std::unique_lock <std::mutex> lock_table(label_lookup_lock);
        auto search = label_lookup_.find(label);
        if (search == label_lookup_.end()) {
            throw std::runtime_error("Label not found");
        }
        tableint internalId = search->second;
        lock_table.unlock();

        markDeletedInternal(internalId, delete_version);
    }


    // Description:
    //   Locates the packed delete marker byte in a physical node's live level 0 header.
    //   Marker operations wrap this byte in std::atomic_ref<unsigned char> so atomic
    //   access doesn't change the stored layout.
    //
    // Inputs:
    //   internalId: Internal ID of the physical node to inspect
    //
    // Returns:
    //   Address of the physical node's packed delete marker byte
    unsigned char *getDeleteMarkPtr(tableint internalId) const {
        return ((unsigned char *)get_slot0(internalId)) + sizeof(version_t) + 2;
    }

    // Description:
    //   Internal ID based deletion helper that is currently accessible through the public C++
    //   class surface. Retires one physical node without changing its graph links. A retired
    //   node isn't excluded from results before its retirement version, and the node remains
    //   available for graph traversal.
    //
    // Inputs:
    //   internalId: Internal ID of the physical node to mark deleted
    //   delete_version: Retirement version, the first version ID at which the node isn't eligible for results
    //
    // Side effects and caller notes:
    //   The caller should serialize deletion writers for this physical node.
    //   Stores the retirement version and increments the deleted element count before atomically
    //   publishing the packed delete marker with release ordering.
    //   Sets only the delete bit while preserving the logical adjacency count and every
    //   other flag bit.
    //   Throws std::runtime_error when the node is already marked deleted.
    void markDeletedInternal(tableint internalId, version_t delete_version) {
        assert(internalId < cur_element_count);
        if (isMarkedDeleted(internalId)) {
            throw std::runtime_error("The requested to delete element is already deleted");
        }

        char* delete_version_address =
            data_level0_memory_ + internalId * size_data_per_element_ + offset_delete_version_;
        memcpy(delete_version_address, &delete_version, sizeof(delete_version));

        num_deleted_ += 1;
        // Atomically set the packed delete bit after writing the retirement version and count
        // release ordering makes sure readers that see the marker can also see those writes
        std::atomic_ref<unsigned char> delete_mark(*getDeleteMarkPtr(internalId));
        delete_mark.fetch_or(DELETE_MARK, std::memory_order_release);
    }


    // Description:
    //   Legacy label based compatibility operation retained from inherited HNSW. Supported
    //   construction keeps deleted element replacement disabled and rejects this operation.
    //
    // Inputs:
    //   label: External label of the physical node requested for unmarking
    //
    // Side effects and caller notes:
    //   Throws std::runtime_error while replacement is disabled, and otherwise returns without mutation.
    void unmarkDelete(labeltype label) {
        if (!allow_replace_deleted_) {
            throw std::runtime_error("Replacement of deleted elements is disabled in constructor");
        }
    }



    // Description:
    //   Legacy internal ID based helper that is currently accessible through the public
    //   C++ class surface. Supported construction keeps deleted element replacement disabled
    //   and rejects this operation.
    //
    // Inputs:
    //   internalId: Internal ID of the physical node to unmark
    //
    // Side effects and caller notes:
    //   Throws std::runtime_error while replacement is disabled, and otherwise returns without mutation.
    void unmarkDeletedInternal(tableint internalId) {
        if (!allow_replace_deleted_) {
            throw std::runtime_error("Replacement of deleted elements is disabled in constructor");
        }
    }


    // Description:
    //   Internal ID based deletion predicate that is currently accessible through the public
    //   C++ class surface. Atomically reads a physical node's packed delete marker with acquire
    //   ordering. A set marker makes the retirement version and deleted element count written before
    //   publication visible to the caller. This overload doesn't apply a queried version ID.
    //
    // Inputs:
    //   internalId: Internal ID of the physical node to inspect
    //
    // Returns:
    //   True when the delete marker is set, otherwise false
    bool isMarkedDeleted(tableint internalId) const {
        // Treat the packed marker byte as atomic so we can read it while deletion is being published
        // load reads the byte without changing it, then & DELETE_MARK checks only the delete bit
        // if that bit is set, acquire ordering makes the retirement version visible before we read it
        std::atomic_ref<unsigned char> delete_mark(*getDeleteMarkPtr(internalId));
        return delete_mark.load(std::memory_order_acquire) & DELETE_MARK;
    }


    // Description:
    //   Internal ID based deletion predicate that is currently accessible through the public
    //   C++ class surface. Checks whether retirement excludes a physical node from results
    //   at a queried version ID. It acquires the packed delete marker before reading the retirement
    //   version.
    //
    // Inputs:
    //   internalId: Internal ID of the physical node to inspect
    //   query_version: Queried version ID whose result eligibility should be checked
    //
    // Returns:
    //   True when the delete marker is set and query_version is at or after the retirement version
    bool isMarkedDeleted(tableint internalId, version_t query_version) const {
        if (!isMarkedDeleted(internalId)) {
            return false;
        }

        // Read the published field with memcpy because the packed layout doesn't guarantee alignment
        version_t delete_version;
        const char* delete_version_address = data_level0_memory_ + internalId * size_data_per_element_ + offset_delete_version_;
        memcpy(&delete_version, delete_version_address, sizeof(delete_version));
        return query_version >= delete_version;
    }


    unsigned short int getListCount(linklistsizeint * ptr) const {
        return *((unsigned short int *)ptr);
    }


    void setListCount(linklistsizeint * ptr, unsigned short int size) const {
        *((unsigned short int*)(ptr))=*((unsigned short int *)&size);
    }


    // Description:
    //   Add a new external label or append a new physical node for an active or deleted label.
    //   Deleted internal ID replacement isn't supported.
    //
    // Inputs:
    //   data_point: Vector stored for the new or existing label
    //   label: External label used to identify the point
    //   replace_deleted: Whether deleted internal ID replacement is requested
    //   version: Version ID used for graph construction and adjacency storage
    //
    // Assumptions:
    //   allow_replace_deleted_ remains false. Mutation version IDs are nondecreasing, and a mutation
    //   at version ID V doesn't overlap a later-version mutation or a query at version V or later.
    //
    // Side effects and caller notes:
    //   Holds the label operation stripe lock returned by getLabelOpMutex(label) through the
    //   delegated integer-level addPoint() call. A replacement request throws before locking.
    void addPoint(const void *data_point, labeltype label, bool replace_deleted = false, size_t version = 0) {
        if ((allow_replace_deleted_ == false) && (replace_deleted == true)) {
            throw std::runtime_error("Replacement of deleted elements is disabled in constructor");
        }

        // lock all operations with element by label
        std::unique_lock <std::mutex> lock_label(getLabelOpMutex(label));
        if (!replace_deleted) {
            addPoint(data_point, label, -1, version);
            return;
        }
    }


    // Description:
    //   Vector replacement. Insert a new physical node for an existing external label without changing the
    //   predecessor's vector. Retire an active predecessor at the supplied version
    //   ID, preserve an earlier deletion, and remap the label after construction.
    //
    // Inputs:
    //   dataPoint: Replacement vector stored by the new physical node
    //   internalId: Internal ID of the predecessor
    //   version: Version ID used to construct the new node and retire an active
    //            predecessor
    //
    // Assumptions:
    //   Called only by integer-level addPoint(), with internalId still mapped to its label and boolean
    //   addPoint() holding the label operation stripe lock returned by getLabelOpMutex(label).
    //
    // Side effects and caller notes:
    //   Graph connections may become visible before label_lookup_ points to the new internal ID.
    //   Failures after node reservation aren't rolled back.
    void updatePoint(const void *dataPoint, tableint internalId, size_t version) {
        labeltype label = getExternalLabel(internalId);
        tableint enterpoint_copy;
        if (!resolveQueryEntryPoint(version, enterpoint_copy)) {
            throw std::runtime_error("Cannot resolve an entry point for the requested update version");
        }

        // Begin construction from the selected entry point's immutable level. Resolving it before
        // reserving storage lets a resolution failure reject without changing update state.
        int maxlevelcopy = element_levels_[enterpoint_copy];
        int curlevel;
        bool oldWasDeleted;
        tableint newInternalId;

        // Claim a distinct internal ID and snapshot the predecessor state needed after graph
        // construction: its maximum level and whether it was already deleted. Keep the external
        // label mapped to the predecessor until the new node is ready.
        {
            std::unique_lock<std::mutex> lock_table(label_lookup_lock);
            if (cur_element_count >= max_elements_) {
                throw std::runtime_error("The number of elements exceeds the specified limit");
            }

            curlevel = element_levels_[internalId];
            oldWasDeleted = isMarkedDeleted(internalId);
            newInternalId = cur_element_count;
            cur_element_count++;
        }

        // Start from empty owned storage rather than copying predecessor state. A null upper-level
        // pointer keeps eventual whole-index cleanup safe if construction throws before allocation.
        linkLists_[newInternalId] = nullptr;
        memset(data_level0_memory_ + newInternalId * size_data_per_element_ + offsetLevel0_, 0, size_data_per_element_);

        // Keep readers from consuming partially built adjacency. Reciprocal connections may make
        // this internal ID graph-reachable before construction finishes.
        std::unique_lock<std::shared_mutex> lock_new_node(link_list_locks_[newInternalId]);
        element_levels_[newInternalId] = curlevel;

        // Give the new node its version ID, external identity, and immutable indexed vector while
        // leaving the predecessor's stored label and vector unchanged
        init_ring_buffer(newInternalId, version);
        memcpy(getExternalLabeLp(newInternalId), &label, sizeof(labeltype));
        set_slot0_vector_data(newInternalId, dataPoint);

        if (curlevel) {
            // Match the predecessor's maximum level with blank adjacency at every upper level
            linkLists_[newInternalId] = (char *) malloc(size_links_per_element_ * curlevel + 1);
            if (linkLists_[newInternalId] == nullptr)
                throw std::runtime_error("Not enough memory: updatePoint failed to allocate linklist");
            memset(linkLists_[newInternalId], 0, size_links_per_element_ * curlevel + 1);
            init_ring_buffer_higher_levels(newInternalId, curlevel, version);
        }

        // Connect the blank node through ordinary insertion behavior. Its adjacency and reciprocal
        // neighbor history are published as new-node construction, not in-place reconnection.
        addConnectionsForNewNode(dataPoint, enterpoint_copy, newInternalId, curlevel, maxlevelcopy, version);

        // Every owned level is now complete, and traversal may consume the new node's adjacency
        lock_new_node.unlock();

        // For an active label, retire the predecessor at this version ID while
        // leaving it in graph topology. For resurrection, preserve its earlier retirement version.
        if (!oldWasDeleted) {
            markDeletedInternal(internalId, version);
        }

        // Point the label at the new node only after the predecessor is handled.
        // The connection changes are already visible, and this step changes only the label mapping.
        std::unique_lock<std::mutex> lock_table(label_lookup_lock);
        label_lookup_[label] = newInternalId;
    }


    // Description:
    //   Descend from the supplied entry point to connect an initialized new node at shared levels.
    //
    // Inputs:
    //   dataPoint: Vector used to select neighbors
    //   entryPointInternalId: Entry point used to begin traversal
    //   newNodeInternalId: Internal ID of the new node
    //   newNodeLevel: Maximum level of the new physical node
    //   entryPointLevel: Maximum level of the entry point
    //   version: Version ID used for traversal and adjacency publication
    //
    // Assumptions:
    //   newNodeInternalId has blank adjacency through newNodeLevel, stores dataPoint, and is
    //   exclusively latched by the caller. The entry point is established and applicable to the
    //   supplied version ID, and entryPointLevel matches its maximum level.
    //
    // Side effects and caller notes:
    //   Publishes the new node's adjacency and reciprocal neighbor updates, archiving preceding
    //   neighbor state when required. The caller handles the first-node case, entry point promotion,
    //   and label lifecycle.
    void addConnectionsForNewNode(
        const void *dataPoint,
        tableint entryPointInternalId,
        tableint newNodeInternalId,
        int newNodeLevel,
        int entryPointLevel,
        size_t version = 0) {
        tableint currObj = entryPointInternalId;
        if (newNodeLevel < entryPointLevel) {
            dist_t curdist = fstdistfunc_(dataPoint, getDataByInternalId(currObj, version), dist_func_param_);
            for (int level = entryPointLevel; level > newNodeLevel; level--) {
                bool changed = true;
                while (changed) {
                    changed = false;
                    unsigned int *data;
                    std::shared_lock<std::shared_mutex> lock(link_list_locks_[currObj]);
                    data = get_linklist_at_level_version(currObj, level, version);
                    int size = getListCount(data);
                    tableint *datal = (tableint *) (data + 1);
#ifdef USE_SSE
                    prefetchDataByInternalId(*datal, version);
#endif
                    for (int i = 0; i < size; i++) {
#ifdef USE_SSE
                        prefetchDataByInternalId(*(datal + i + 1), version);
#endif
                        tableint cand = datal[i];
                        if (cand < 0 || cand > max_elements_)
                            throw std::runtime_error("cand error");
                        dist_t d = fstdistfunc_(dataPoint, getDataByInternalId(cand, version), dist_func_param_);
                        if (d < curdist) {
                            curdist = d;
                            currObj = cand;
                            changed = true;
                        }
                    }
                }
            }
        }

        bool epDeleted = isMarkedDeleted(entryPointInternalId);
        for (int level = std::min(newNodeLevel, entryPointLevel); level >= 0; level--) {
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> topCandidates = searchBaseLayer(
                    currObj, dataPoint, level, version);
            if (epDeleted || topCandidates.empty()) {
                topCandidates.emplace(fstdistfunc_(dataPoint, getDataByInternalId(entryPointInternalId, version), dist_func_param_), entryPointInternalId);
                if (topCandidates.size() > ef_construction_)
                    topCandidates.pop();
            }
            currObj = mutuallyConnectNewElement(dataPoint, newNodeInternalId, topCandidates, level, version);
        }
    }


    std::vector<tableint> getConnectionsWithLock(tableint internalId, int level, size_t version = 0) {
        std::shared_lock<std::shared_mutex> lock(link_list_locks_[internalId]);
        unsigned int *data = get_linklist_at_level_version(internalId, level, version);
        int size = getListCount(data);
        std::vector<tableint> result(size);
        tableint *ll = (tableint *) (data + 1);
        memcpy(result.data(), ll, size * sizeof(tableint));
        return result;
    }


    // Description:
    //   Add and connect a new physical node for a new label or route an existing label through
    //   updatePoint().
    //
    // Inputs:
    //   data_point: Vector stored for the new or existing label
    //   label: External label for the point
    //   level: Explicit level for a new node when greater than zero, otherwise a random level is used
    //          Ignored for an existing label because a vector replacement keeps the predecessor's level
    //   version: Version ID used for graph construction and adjacency storage
    //
    // Returns:
    //   Internal ID of a new node, or the predecessor ID after a vector replacement
    //
    // Assumptions:
    //   Existing-label and concurrent calls enter through boolean addPoint() under its mutation
    //   contract. Direct calls are limited to isolated new-label construction with nondecreasing
    //   version IDs.
    //
    // Side effects and caller notes:
    //   New-label insertion may update the most recent entry point and retained entry point history.
    tableint addPoint(const void *data_point, labeltype label, int level, size_t version = 0) {
        tableint cur_c = 0;
        {
            // Check the label table before allocating new node storage. Existing labels use
            // the update path, while new labels reserve the next internal ID and publish its mapping
            std::unique_lock <std::mutex> lock_table(label_lookup_lock);
            auto search = label_lookup_.find(label);
            if (search != label_lookup_.end()) {
                tableint existingInternalId = search->second;
                lock_table.unlock();

                updatePoint(data_point, existingInternalId, version);

                return existingInternalId;
            }

            if (cur_element_count >= max_elements_) {
                throw std::runtime_error("The number of elements exceeds the specified limit");
            }

            cur_c = cur_element_count;
            cur_element_count++;
            label_lookup_[label] = cur_c;
        }

        // Take the exclusive global lock before the new node's latch, matching the lock order used
        // elsewhere, and keep it while the graph level is generated. Hold the node's latch through
        // construction and store its level before any new connections can reference it
        std::unique_lock<std::shared_mutex> templock(global);
        std::unique_lock<std::shared_mutex> lock_el(link_list_locks_[cur_c]);
        int curlevel = getRandomLevel(mult_);
        if (level > 0)
            curlevel = level;

        element_levels_[cur_c] = curlevel;

        // Copy the most recent entry point and maximum level while the global lock is still held
        // A node that can't replace this entry point releases the lock immediately, while a higher level node holds it through publication
        int maxlevelcopy = maxlevel_;
        tableint enterpoint_copy = enterpoint_node_;
        if (curlevel <= maxlevelcopy)
            templock.unlock();

        // Initialize the most recent level 0 list, history pointer, label, and vector before traversal
        // so the node storage is ready when its connections are published
        memset(data_level0_memory_ + cur_c * size_data_per_element_ + offsetLevel0_, 0, size_data_per_element_);
        init_ring_buffer(cur_c, version);
        memcpy(getExternalLabeLp(cur_c), &label, sizeof(labeltype));
        set_slot0_vector_data(cur_c, data_point);

        // Allocate current adjacency state and history metadata for every higher level owned by this node
        if (curlevel) {
            linkLists_[cur_c] = (char *) malloc(size_links_per_element_ * curlevel + 1);
            if (linkLists_[cur_c] == nullptr)
                throw std::runtime_error("Not enough memory: addPoint failed to allocate linklist");
            memset(linkLists_[cur_c], 0, size_links_per_element_ * curlevel + 1);
            init_ring_buffer_higher_levels(cur_c, curlevel, version);
        }

        if ((signed)enterpoint_copy != -1) {
            // Connect the initialized node through the same new-node path used by vector replacement
            addConnectionsForNewNode(data_point, enterpoint_copy, cur_c, curlevel, maxlevelcopy, version);
        } else {
            // The first node has no existing graph to connect to, so it becomes the initial entry point
            // and starts the first entry point version
            enterpoint_node_ = 0;
            maxlevel_ = curlevel;
            enterpoint_version_ = version;
        }

        // A node above the current maximum becomes the new entry point
        // When this happens in a newer version, save the previous entry point before publishing
        // the new node and maximum level together
        if (curlevel > maxlevelcopy) {
            // Save the previous entry point only for the first entry point replacement in a newer version
            // because later replacements in the same version belong to the same graph state
            if ((signed)enterpoint_copy != -1 && version > enterpoint_version_) {
                if constexpr (HISTORICAL_SLOTS > 0) {
                    bool discarded_entry_point = historical_entry_point_count_ == HISTORICAL_SLOTS;

                    // Make room in the fixed size entry point history by removing its oldest record when full
                    if (discarded_entry_point) {
                        for (adjlist_slot_t i = 1; i < HISTORICAL_SLOTS; i++) {
                            historical_entry_points_[i - 1] = historical_entry_points_[i];
                        }
                    } else {
                        historical_entry_point_count_++;
                    }

                    historical_entry_points_[historical_entry_point_count_ - 1] = {enterpoint_version_, enterpoint_copy};

                    // Once the oldest entry point is discarded, earlier versions can no longer
                    // start from a node known to belong to their graph
                    if (discarded_entry_point) {
                        advanceMinimumValidVersion(historical_entry_points_[0].version);
                    }
                } else {
                    // Without entry point history only the incoming entry point remains usable
                    advanceMinimumValidVersion(version);
                }
                enterpoint_version_ = version;
            }
            enterpoint_node_ = cur_c;
            maxlevel_ = curlevel;
        }
        return cur_c;
    }

    // Description:
    //   Search the graph as it stood at the queried version.
    //   Search starts from the entry point that was active at the queried version.
    //   A strict query rejects a version below the minimum valid version before traversal, while a relaxed query
    //   continues until startup or traversal needs expired history.
    //
    // Inputs:
    //   query_data: Query vector
    //   k: Maximum number of results to return
    //   status: Nonnull output set to Ok or ExpiredVersion
    //   isIdAllowed: Optional filter applied to result labels
    //   version: Queried graph version
    //
    // Returns:
    //   Priority queue of distance and external label pairs containing up to k results
    //   with the farthest result at the top
    //
    // Side effects and caller notes:
    //   Writes status and records adjacency expansions and summed adjacency sizes at every level
    //   when HNSW_ENABLE_METRICS is enabled.
    //   Search doesn't mutate graph storage.
    //   A strict query doesn't retain or lock graph history for the rest of traversal.
    std::priority_queue<std::pair<dist_t, labeltype >>
    searchKnn(const void *query_data, size_t k, QueryStatus* status, BaseFilterFunctor* isIdAllowed = nullptr, size_t version = 0) const {
        *status = QueryStatus::Ok;

        std::priority_queue<std::pair<dist_t, labeltype >> result;
        if (cur_element_count == 0) return result;

        // Select the entry point that was active at the queried version and use its immutable level
        // instead of maxlevel_, which may describe a newer graph
        tableint currObj;
        if (!resolveQueryEntryPoint(version, currObj)) {
            *status = QueryStatus::ExpiredVersion;
            return result;
        }
        int query_max_level = element_levels_[currObj];

        // Greedily search the higher levels from top to bottom, carrying the closest node found
        // at each level into the next one
        dist_t curdist = fstdistfunc_(query_data, getDataByInternalId(currObj, version), dist_func_param_);

        for (int level = query_max_level; level > 0; level--) {
            bool changed = true;
            while (changed) {
                changed = false;
                {
                    std::shared_lock<std::shared_mutex> lock(link_list_locks_[currObj]);
                    unsigned int *data = (unsigned int *) get_linklist_version(currObj, level, version);

                    if (!data) {
                        *status = QueryStatus::ExpiredVersion;
                        return result;
                    }

                    int size = getListCount(data);
#if HNSW_ENABLE_METRICS
                    metric_hops++;
                    metric_distance_computations+=size;
#endif

                    tableint *datal = (tableint *) (data + 1);
                    for (int i = 0; i < size; i++) {
                        tableint cand = datal[i];
                        if (cand < 0 || cand > max_elements_)
                            throw std::runtime_error("cand error");
                        dist_t d = fstdistfunc_(query_data, getDataByInternalId(cand, version), dist_func_param_);

                        if (d < curdist) {
                            curdist = d;
                            currObj = cand;
                            changed = true;
                        }
                    }
                }
            }
        }

        // Search level 0 from the closest node found above. Use the simpler path only when
        // there are no deleted nodes or label filters to check
        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> top_candidates;
        bool bare_bone_search = !num_deleted_ && !isIdAllowed;
        QueryStatus base_layer_status = QueryStatus::Ok;
        if (bare_bone_search) {
            top_candidates = searchBaseLayerST<true>(
                    currObj, query_data, std::max(ef_, k), &base_layer_status, isIdAllowed, nullptr, version);
        } else {
            top_candidates = searchBaseLayerST<false>(
                    currObj, query_data, std::max(ef_, k), &base_layer_status, isIdAllowed, nullptr, version);
        }
        if (base_layer_status == QueryStatus::ExpiredVersion) {
            *status = QueryStatus::ExpiredVersion;
            return result;
        }

        // Keep the nearest k candidates and convert their internal IDs to external labels
        // while preserving the farthest first result queue expected by callers
        while (top_candidates.size() > k) {
            top_candidates.pop();
        }

        while (top_candidates.size() > 0) {
            std::pair<dist_t, tableint> rez = top_candidates.top();
            result.push(std::pair<dist_t, labeltype>(rez.first, getExternalLabel(rez.second)));
            top_candidates.pop();
        }
        return result;
    }


    // Description:
    //   Search the graph as it stood at the queried version until the stop condition finishes.
    //   Search starts from the entry point that was active at the queried version.
    //   A strict query rejects a version below the minimum valid version before traversal, while a relaxed query
    //   continues until startup or traversal needs expired history.
    //
    // Inputs:
    //   query_data: Query vector
    //   stop_condition: Controls level 0 candidate admission, result retention, stopping, and final filtering
    //   status: Nonnull output set to Ok or ExpiredVersion
    //   isIdAllowed: Optional filter applied to result labels
    //   version: Queried graph version
    //
    // Returns:
    //   Distance and external label pairs retained after the stop condition filters the candidate list
    //
    // Side effects and caller notes:
    //   The supplied stop condition may update its state during the search.
    //   Writes status and records adjacency expansions and summed adjacency sizes at every level
    //   when HNSW_ENABLE_METRICS is enabled.
    //   Search doesn't mutate graph storage.
    //   A strict query doesn't retain or lock graph history for the rest of traversal.
    std::vector<std::pair<dist_t, labeltype >>
    searchStopConditionClosest(
        const void *query_data,
        BaseSearchStopCondition<dist_t>& stop_condition,
        QueryStatus* status,
        BaseFilterFunctor* isIdAllowed = nullptr,
        size_t version = 0) const {
        *status = QueryStatus::Ok;
        std::vector<std::pair<dist_t, labeltype >> result;
        if (cur_element_count == 0) return result;

        // Select the entry point that was active at the queried version and use its immutable level
        // instead of maxlevel_, which may describe a newer graph
        tableint currObj;
        if (!resolveQueryEntryPoint(version, currObj)) {
            *status = QueryStatus::ExpiredVersion;
            return result;
        }
        int query_max_level = element_levels_[currObj];

        // Greedily search the higher levels from top to bottom, carrying the closest node found
        // at each level into the next one
        dist_t curdist = fstdistfunc_(query_data, getDataByInternalId(currObj, version), dist_func_param_);

        for (int level = query_max_level; level > 0; level--) {
            bool changed = true;
            while (changed) {
                changed = false;
                {
                    std::shared_lock<std::shared_mutex> lock(link_list_locks_[currObj]);
                    unsigned int *data = (unsigned int *) get_linklist_version(currObj, level, version);

                    if (!data) {
                        *status = QueryStatus::ExpiredVersion;
                        return result;
                    }

                    int size = getListCount(data);
#if HNSW_ENABLE_METRICS
                    metric_hops++;
                    metric_distance_computations+=size;
#endif

                    tableint *datal = (tableint *) (data + 1);
                    for (int i = 0; i < size; i++) {
                        tableint cand = datal[i];
                        if (cand < 0 || cand > max_elements_)
                            throw std::runtime_error("cand error");
                        dist_t d = fstdistfunc_(query_data, getDataByInternalId(cand, version), dist_func_param_);

                        if (d < curdist) {
                            curdist = d;
                            currObj = cand;
                            changed = true;
                        }
                    }
                }
            }
        }

        // Search level 0 from the closest node found above and let the stop condition
        // decide which results to keep and when the search can finish
        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> top_candidates;
        QueryStatus base_layer_status = QueryStatus::Ok;
        top_candidates = searchBaseLayerST<false>(currObj, query_data, 0, &base_layer_status, isIdAllowed, &stop_condition, version);

        if (base_layer_status == QueryStatus::ExpiredVersion) {
            *status = QueryStatus::ExpiredVersion;
            return result;
        }

        // Reverse the farthest first candidate queue into result order and convert internal node IDs
        // to external labels before the stop condition applies its final result filter
        size_t sz = top_candidates.size();
        result.resize(sz);
        while (!top_candidates.empty()) {
            const std::pair<dist_t, tableint> candidate = top_candidates.top();
            result[--sz] = std::pair<dist_t, labeltype>(
                candidate.first, getExternalLabel(candidate.second));
            top_candidates.pop();
        }

        stop_condition.filter_results(result);

        return result;
    }


    void checkIntegrity() {
        int connections_checked = 0;
        std::vector <int > inbound_connections_num(cur_element_count, 0);
        for (int i = 0; i < cur_element_count; i++) {
            for (int l = 0; l <= element_levels_[i]; l++) {
                linklistsizeint *ll_cur = nullptr;
                if (l == 0) {
                    ll_cur = (linklistsizeint *)(get_slot0(i) + sizeof(version_t));
                } else {
                    ll_cur = (linklistsizeint *)(get_upper_slot0(i, l) + sizeof(version_t));
                }
                int size = getListCount(ll_cur);
                tableint *data = (tableint *) (ll_cur + 1);
                std::unordered_set<tableint> s;
                for (int j = 0; j < size; j++) {
                    assert(data[j] < cur_element_count);
                    assert(data[j] != i);
                    inbound_connections_num[data[j]]++;
                    s.insert(data[j]);
                    connections_checked++;
                }
                assert(s.size() == size);
            }
        }
        if (cur_element_count > 1) {
            int min1 = inbound_connections_num[0], max1 = inbound_connections_num[0];
            for (int i=0; i < cur_element_count; i++) {
                assert(inbound_connections_num[i] > 0);
                min1 = std::min(inbound_connections_num[i], min1);
                max1 = std::max(inbound_connections_num[i], max1);
            }
            std::cout << "Min inbound: " << min1 << ", Max inbound:" << max1 << "\n";
        }
        std::cout << "integrity ok, checked " << connections_checked << " connections\n";
    }
};

}  // namespace hnswlib
