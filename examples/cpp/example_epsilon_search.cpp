// Modified from hnswlib (https://github.com/nmslib/hnswlib, commit c1b9b79a) for Rewind-HNSW by Kaisong Huang and Victor Shea, 2025 to 2026.
#include "../../hnswlib/hnswlib.h"

typedef unsigned int docidtype;
typedef float dist_t;

// Builds an index of random vectors and runs five epsilon searches for random queries, printing how
// many vectors each search finds within the squared distance epsilon2 of its query.
int main() {
    int dim = 16; // Dimension of the elements
    int max_elements = 10000; // Maximum number of elements, should be known beforehand
    // M is tightly connected with the internal dimensionality of the data
    // and strongly affects the memory consumption
    int M = 16;
    int ef_construction = 200; // Controls index search speed/build speed tradeoff
    // Minimum number of candidates to search in the epsilon region, similar to ef
    int min_num_candidates = 100;

    int num_queries = 5;
    float epsilon2 = 2.0; // Squared distance to query

    // Build an empty index
    hnswlib::L2Space space(dim);
    hnswlib::HierarchicalNSW<dist_t> *alg_hnsw =
        new hnswlib::HierarchicalNSW<dist_t>(&space, max_elements, M, ef_construction);

    // Generate random data
    std::mt19937 rng;
    rng.seed(47);
    std::uniform_real_distribution<> distrib_real;

    size_t data_point_size = space.get_data_size();
    char *data = new char[data_point_size * max_elements];
    for (int i = 0; i < max_elements; i++) {
        char *point_data = data + i * data_point_size;
        for (int j = 0; j < dim; j++) {
            char *vec_data = point_data + j * sizeof(float);
            float value = distrib_real(rng);
            *(float *)vec_data = value;
        }
    }

    // Add data to index
    for (int i = 0; i < max_elements; i++) {
        hnswlib::labeltype label = i;
        char *point_data = data + i * data_point_size;
        alg_hnsw->addPoint(point_data, label);
    }

    // Query random vectors
    for (int i = 0; i < num_queries; i++) {
        char *query_data = new char[data_point_size];
        for (int j = 0; j < dim; j++) {
            size_t offset = j * sizeof(float);
            char *vec_data = query_data + offset;
            float value = distrib_real(rng);
            *(float *)vec_data = value;
        }
        std::cout << "Query #" << i << "\n";
        hnswlib::EpsilonSearchStopCondition<dist_t> stop_condition(epsilon2, min_num_candidates,
                                                                   max_elements);
        hnswlib::QueryStatus status = hnswlib::QueryStatus::Ok;
        std::vector<std::pair<float, hnswlib::labeltype>> result =
            alg_hnsw->searchStopConditionClosest(query_data, stop_condition, &status);
        size_t num_vectors = result.size();
        std::cout << "Found " << num_vectors << " vectors\n";
        delete[] query_data;
    }

    delete[] data;
    delete alg_hnsw;
    return 0;
}
