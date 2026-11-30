// Focused regression for the per-thread encode and decode buffers
//
// 1. A failed buffer growth keeps the previous buffer, so the retry doesn't free it twice
// 2. Thread exit frees the final buffer once
//
// The test replaces the global allocation functions so one allocation can throw and releases of a
// watched buffer can be counted. Every form forwards to malloc and free, which
// keeps AddressSanitizer
// builds consistent. Each accessor runs on a fresh thread, which starts with empty buffers.

#include "../../hnswlib/hnswlib.h"

#include <atomic>
#include <cstdlib>
#include <iostream>
#include <new>
#include <string>
#include <thread>

using TestIndex = hnswlib::HierarchicalNSW<float>;

// Set by the test to make the next operator new throw std::bad_alloc
static std::atomic<bool> fail_next_allocation{false};
// The buffer whose releases are counted, or nullptr when none is watched
static std::atomic<void *> watched{nullptr};
// How often the watched buffer was released since the test last reset the count
static std::atomic<int> watched_releases{0};

// Allocates with malloc, or throws std::bad_alloc once when the test asked for a failure.
void *operator new(std::size_t size) {
    if (fail_next_allocation.exchange(false)) {
        throw std::bad_alloc();
    }
    void *allocation = std::malloc(size == 0 ? 1 : size);
    if (allocation == nullptr) {
        throw std::bad_alloc();
    }
    return allocation;
}
// Counts a release of the watched buffer, then frees with free. Every other delete forwards here.
void operator delete(void *allocation) noexcept {
    if (allocation != nullptr && allocation == watched.load()) {
        watched_releases.fetch_add(1);
    }
    std::free(allocation);
}
// Forwards to operator new, so an injected failure also reaches array allocations.
void *operator new[](std::size_t size) {
    return ::operator new(size);
}
// Allocates with malloc and never throws, as the nothrow form must.
void *operator new(std::size_t size, const std::nothrow_t &) noexcept {
    return std::malloc(size == 0 ? 1 : size);
}
// Allocates with malloc and never throws, as the nothrow form must.
void *operator new[](std::size_t size, const std::nothrow_t &) noexcept {
    return std::malloc(size == 0 ? 1 : size);
}
// Forwards to operator delete, so a release of the watched buffer is counted in any form.
void operator delete[](void *allocation) noexcept {
    ::operator delete(allocation);
}
// Forwards to operator delete, so a release of the watched buffer is counted in any form.
void operator delete(void *allocation, std::size_t) noexcept {
    ::operator delete(allocation);
}
// Forwards to operator delete, so a release of the watched buffer is counted in any form.
void operator delete[](void *allocation, std::size_t) noexcept {
    ::operator delete(allocation);
}
// Forwards to operator delete, so a release of the watched buffer is counted in any form.
void operator delete(void *allocation, const std::nothrow_t &) noexcept {
    ::operator delete(allocation);
}
// Forwards to operator delete, so a release of the watched buffer is counted in any form.
void operator delete[](void *allocation, const std::nothrow_t &) noexcept {
    ::operator delete(allocation);
}

// Prints PASS or FAIL with the message, and ends the test with exit code 1 on a failure.
static void require_true(bool expression, const std::string &message) {
    std::cout << (expression ? "PASS: " : "FAIL: ") << message << "\n";
    if (!expression) {
        std::exit(1);
    }
}

// Sizes one accessor's buffer for the smaller index, makes the larger index's growth fail, retries
// it, then watches the grown buffer until the thread exits.
template <typename Accessor>
static void check_scratch(const std::string &name, Accessor scratch, const TestIndex &small_index,
                          const TestIndex &large_index) {
    bool failed_growth_threw = false;
    bool previous_buffer_kept = false;
    bool retry_released_previous_once = false;
    std::thread worker([&] {
        void *previous = scratch(small_index);
        watched_releases.store(0);
        watched.store(previous);
        fail_next_allocation.store(true);
        try {
            scratch(large_index);
        } catch (const std::bad_alloc &) {
            failed_growth_threw = true;
        }
        fail_next_allocation.store(false);

        // Stop before the retry if the failed growth released the buffer, because the retry would
        // free it again
        previous_buffer_kept = watched_releases.load() == 0 && scratch(small_index) == previous;
        if (!previous_buffer_kept) {
            return;
        }
        void *grown = scratch(large_index);
        retry_released_previous_once = grown != previous && watched_releases.load() == 1;
        watched_releases.store(0);
        watched.store(grown);
    });
    worker.join();
    // Diagnostic strings can reuse the freed address, so stop watching before constructing them
    const int thread_exit_releases = watched_releases.load();
    watched.store(nullptr);

    require_true(failed_growth_threw, name + " growth reports the injected std::bad_alloc");
    require_true(previous_buffer_kept, name + " keeps its previous buffer after a failed growth");
    require_true(retry_released_previous_once, name + " retry releases the previous buffer once");
    require_true(thread_exit_releases == 1, name + " is released once when its thread exits");
}

// Returns the calling thread's encode buffer, sized for the index.
static void *encode_scratch_of(const TestIndex &index) {
    return index.get_encode_scratch();
}

// Returns the calling thread's decode buffer, sized for the index.
static void *decode_scratch_of(const TestIndex &index) {
    return index.get_decode_scratch();
}

// Runs the failed growth check on the encode buffer and then on the decode buffer.
int main() {
    // M 2 and M 8 give encode buffers of 4 and 16 internal IDs, so the second index needs a
    // larger buffer
    hnswlib::L2Space space(1);
    TestIndex small_index(&space, 4, 2, 10, 100);
    TestIndex large_index(&space, 4, 8, 10, 100);

    check_scratch("encode scratch", encode_scratch_of, small_index, large_index);
    check_scratch("decode scratch", decode_scratch_of, small_index, large_index);
    return 0;
}
