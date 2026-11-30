// Modified from hnswlib (https://github.com/nmslib/hnswlib, commit c1b9b79a) for Rewind-HNSW by Kaisong Huang and Victor Shea, 2025 to 2026.
#include "../../hnswlib/hnswlib.h"
#include <thread>

// Multithreaded executor: calls fn(id, threadId) for each id from start up to, not including, end,
// on numThreads threads (0 means one per hardware thread). After a call throws, the threads stop
// taking ids and the last exception is rethrown.
// The helper function is copied from nmslib. An alternative is using #pragma omp parallel for or
// any other C++ threading.
template <class Function>
inline void ParallelFor(size_t start, size_t end, size_t numThreads, Function fn) {
    if (numThreads <= 0) {
        numThreads = std::thread::hardware_concurrency();
    }

    if (numThreads == 1) {
        for (size_t id = start; id < end; id++) {
            fn(id, 0);
        }
    } else {
        std::vector<std::thread> threads;
        std::atomic<size_t> current(start);

        // keep track of exceptions in threads
        // https://stackoverflow.com/a/32428427/1713196
        std::exception_ptr lastException = nullptr;
        std::mutex lastExceptMutex;

        for (size_t threadId = 0; threadId < numThreads; ++threadId) {
            threads.push_back(std::thread([&, threadId] {
                while (true) {
                    size_t id = current.fetch_add(1);

                    if (id >= end) {
                        break;
                    }

                    try {
                        fn(id, threadId);
                    } catch (...) {
                        std::unique_lock<std::mutex> lastExcepLock(lastExceptMutex);
                        lastException = std::current_exception();
                        /*
                         * This will work even when current is the largest value that
                         * size_t can fit, because fetch_add returns the previous value
                         * before the increment (what will result in overflow
                         * and produce 0 instead of current + 1).
                         */
                        current = end;
                        break;
                    }
                }
            }));
        }
        for (auto &thread : threads) {
            thread.join();
        }
        if (lastException) {
            std::rethrow_exception(lastException);
        }
    }
}

// Filter that allows labels divisible by divisor
class PickDivisibleIds : public hnswlib::BaseFilterFunctor {
    unsigned int divisor = 1;

  public:
    // Keeps the divisor. A divisor of 0 would divide by zero in operator().
    PickDivisibleIds(unsigned int divisor) : divisor(divisor) {
        assert(divisor != 0);
    }
    // Returns true when the search may return this label.
    bool operator()(hnswlib::labeltype label_id) {
        return label_id % divisor == 0;
    }
};

// Builds an index of random vectors on 20 threads and queries each vector on 20 threads with a
// filter that allows only even labels. It prints an error line for every odd label a search
// returns, so a correct run prints nothing.
int main() {
    int dim = 16; // Dimension of the elements
    int max_elements = 10000; // Maximum number of elements, should be known beforehand
    // M is tightly connected with the internal dimensionality of the data
    // and strongly affects the memory consumption
    int M = 16;
    int ef_construction = 200; // Controls index search speed/build speed tradeoff
    int num_threads = 20; // Number of threads for operations with index

    // Build an empty index
    hnswlib::L2Space space(dim);
    hnswlib::HierarchicalNSW<float> *alg_hnsw =
        new hnswlib::HierarchicalNSW<float>(&space, max_elements, M, ef_construction);

    // Generate random data
    std::mt19937 rng;
    rng.seed(47);
    std::uniform_real_distribution<> distrib_real;
    float *data = new float[dim * max_elements];
    for (int i = 0; i < dim * max_elements; i++) {
        data[i] = distrib_real(rng);
    }

    // Add data to index
    ParallelFor(0, max_elements, num_threads, [&](size_t row, size_t threadId) {
        alg_hnsw->addPoint((void *)(data + dim * row), row);
    });

    // Create filter that allows only even labels
    PickDivisibleIds pickIdsDivisibleByTwo(2);

    // Query the elements for themselves with filter and check returned labels
    int k = 10;
    std::vector<hnswlib::labeltype> neighbors(max_elements * k);
    ParallelFor(0, max_elements, num_threads, [&](size_t row, size_t threadId) {
        hnswlib::QueryStatus status = hnswlib::QueryStatus::Ok;
        std::priority_queue<std::pair<float, hnswlib::labeltype>> result =
            alg_hnsw->searchKnn(data + dim * row, k, &status, &pickIdsDivisibleByTwo);
        for (int i = 0; i < k; i++) {
            hnswlib::labeltype label = result.top().second;
            result.pop();
            neighbors[row * k + i] = label;
        }
    });

    for (hnswlib::labeltype label : neighbors) {
        if (label % 2 == 1) {
            std::cout << "Error: found odd label\n";
        }
    }

    delete[] data;
    delete alg_hnsw;
    return 0;
}
