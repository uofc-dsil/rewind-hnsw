// Modified from hnswlib (https://github.com/nmslib/hnswlib, commit c1b9b79a) for Rewind-HNSW by Kaisong Huang and Victor Shea, 2025 to 2026.
#include "../../hnswlib/hnswlib.h"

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

// Builds an index of random vectors and queries each vector with a filter that allows only even
// labels. It prints an error line for every odd label a search returns, so a correct run
// prints nothing.
int main() {
    int dim = 16; // Dimension of the elements
    int max_elements = 10000; // Maximum number of elements, should be known beforehand
    // M is tightly connected with the internal dimensionality of the data
    // and strongly affects the memory consumption
    int M = 16;
    int ef_construction = 200; // Controls index search speed/build speed tradeoff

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
    for (int i = 0; i < max_elements; i++) {
        alg_hnsw->addPoint(data + i * dim, i);
    }

    // Create filter that allows only even labels
    PickDivisibleIds pickIdsDivisibleByTwo(2);

    // Query the elements for themselves with filter and check returned labels
    int k = 10;
    for (int i = 0; i < max_elements; i++) {
        hnswlib::QueryStatus status = hnswlib::QueryStatus::Ok;
        std::vector<std::pair<float, hnswlib::labeltype>> result =
            alg_hnsw->searchKnnCloserFirst(data + i * dim, k, &status, &pickIdsDivisibleByTwo);
        for (auto item : result) {
            if (item.second % 2 == 1) {
                std::cout << "Error: found odd label\n";
            }
        }
    }

    delete[] data;
    delete alg_hnsw;
    return 0;
}
