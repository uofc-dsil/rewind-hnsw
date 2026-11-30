// Modified from hnswlib (https://github.com/nmslib/hnswlib, commit c1b9b79a) for Rewind-HNSW by Kaisong Huang and Victor Shea, 2025 to 2026.
#include "../../hnswlib/hnswlib.h"

// Builds an index of random vectors, queries each vector for its nearest neighbor and prints the
// recall, then saves the index, loads it back and prints the recall of the loaded copy.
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

    // Query the elements for themselves and measure recall
    float correct = 0;
    for (int i = 0; i < max_elements; i++) {
        hnswlib::QueryStatus status = hnswlib::QueryStatus::Ok;
        std::priority_queue<std::pair<float, hnswlib::labeltype>> result =
            alg_hnsw->searchKnn(data + i * dim, 1, &status);
        hnswlib::labeltype label = result.top().second;
        if (label == i) {
            correct++;
        }
    }
    float recall = correct / max_elements;
    std::cout << "Recall: " << recall << "\n";

    // Serialize index
    std::string hnsw_path = "hnsw.bin";
    alg_hnsw->saveIndex(hnsw_path);
    delete alg_hnsw;

    // Deserialize index and check recall
    alg_hnsw = new hnswlib::HierarchicalNSW<float>(&space, hnsw_path);
    correct = 0;
    for (int i = 0; i < max_elements; i++) {
        hnswlib::QueryStatus status = hnswlib::QueryStatus::Ok;
        std::priority_queue<std::pair<float, hnswlib::labeltype>> result =
            alg_hnsw->searchKnn(data + i * dim, 1, &status);
        hnswlib::labeltype label = result.top().second;
        if (label == i) {
            correct++;
        }
    }
    recall = correct / max_elements;
    std::cout << "Recall of deserialized index: " << recall << "\n";

    delete[] data;
    delete alg_hnsw;
    return 0;
}
