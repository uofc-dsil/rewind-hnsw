// Historical query results on a graph of random vectors, built batch by batch through addPoint
//
// 1. Insert 1,200 random vectors in six batches, one version each
// 2. For each version, build a reference index from the batches up to that version alone
// 3. A query at that version on the full index must return exactly what the reference returns,
//    because later batches never change what an earlier version reads
// 4. Each result is also checked against the rule that says which labels a version sees, and
//    against exact neighbors, so the two indexes can't be wrong together
// 5. Repeat with deletions in every batch after the first
//
// The same source is built with HNSW_MAX_VERSIONS at least the number of batches, where every
// version must answer, and below it, where lists drop states. There a version at or above the
// minimum valid version must answer exactly, and an older one answers exactly or reports
// ExpiredVersion with no result. Strict mode has its own case in version_edge_cases_test.cpp
//
// One build thread and one seed make the reference comparison exact

#include "../../hnswlib/hnswlib.h"
#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <random>
#include <utility>
#include <vector>

constexpr size_t kDimensions = 8;
constexpr size_t kBatchCount = 6;
constexpr size_t kBatchSize = 200;
constexpr size_t kVectorCount = kBatchCount * kBatchSize;
constexpr size_t kQueryCount = 100;
constexpr size_t kResultCount = 10;
constexpr size_t kConstructionM = 8;
constexpr size_t kEfConstruction = 50;
constexpr size_t kSearchEf = 60;
constexpr size_t kConstructionSeed = 100;
constexpr double kMinimumRecall = 0.9;
constexpr size_t kNeverDeleted = kBatchCount;

typedef hnswlib::HierarchicalNSW<float> Index;
typedef std::vector<std::pair<float, hnswlib::labeltype>> Results;

// Prints each assertion result and exits immediately when a regression is found
static void require_true(bool expression, const char *message) {
    std::cout << (expression ? "PASS: " : "FAIL: ") << message << "\n";
    if (!expression) {
        std::exit(1);
    }
}

// Fill count vectors with coordinates in [0, 1). The values come straight from the generator's
// integers, so every standard library produces the same vectors
static std::vector<float> make_vectors(size_t count, unsigned seed) {
    std::mt19937 generator(seed);
    std::vector<float> vectors(count * kDimensions);
    for (float &coordinate : vectors) {
        coordinate = static_cast<float>(generator() % 10000) / 10000.0f;
    }
    return vectors;
}

// The batch that inserts a label, which is also the version ID of that batch
static size_t insert_version(hnswlib::labeltype label) {
    return label / kBatchSize;
}

// The version that deletes a label, or kNeverDeleted. With deletions, batch b deletes the labels
// of earlier batches whose last digit is b, which is a tenth of them
static size_t delete_version(hnswlib::labeltype label, bool with_deletions) {
    if (!with_deletions) {
        return kNeverDeleted;
    }
    const size_t last_digit = label % 10;
    if (last_digit > insert_version(label) && last_digit < kBatchCount) {
        return last_digit;
    }
    return kNeverDeleted;
}

// Whether a query at this version should see the label: inserted by then and not deleted by then
static bool is_visible(hnswlib::labeltype label, size_t version, bool with_deletions) {
    return insert_version(label) <= version && delete_version(label, with_deletions) > version;
}

// Apply batches 0 to last_batch in order, each batch's insertions and then its deletions
static void apply_batches(Index &index, const std::vector<float> &vectors, size_t last_batch,
                          bool with_deletions) {
    for (size_t batch = 0; batch <= last_batch; batch++) {
        const size_t first_label = batch * kBatchSize;
        for (size_t label = first_label; label < first_label + kBatchSize; label++) {
            index.addPoint(&vectors[label * kDimensions], label, false, batch);
        }
        for (size_t label = 0; label < first_label; label++) {
            if (delete_version(label, with_deletions) == batch) {
                index.markDelete(label, batch);
            }
        }
    }
}

// Squared distance between a query and a stored vector
static float squared_distance(const float *query, const float *vector) {
    float sum = 0.0f;
    for (size_t i = 0; i < kDimensions; i++) {
        const float difference = query[i] - vector[i];
        sum += difference * difference;
    }
    return sum;
}

// Squared distance of the exact kResultCount-th nearest vector that is visible at a version
static float exact_boundary_distance(const std::vector<float> &vectors, const float *query,
                                     size_t version, bool with_deletions) {
    std::vector<float> distances;
    for (size_t label = 0; label < kVectorCount; label++) {
        if (is_visible(label, version, with_deletions)) {
            distances.push_back(squared_distance(query, &vectors[label * kDimensions]));
        }
    }
    std::sort(distances.begin(), distances.end());
    return distances[kResultCount - 1];
}

// What the queries of one index showed, summed over every version and query
struct Tally {
    size_t answered = 0; // Queries that returned status Ok
    // ExpiredVersion below the minimum valid version, which is allowed
    size_t expired_below_minimum = 0;
    size_t expired_with_results = 0; // ExpiredVersion that still returned results
    size_t expired_at_kept_version = 0; // ExpiredVersion at or above the minimum valid version
    size_t differs_from_reference = 0; // Ok results that aren't the reference's results
    size_t wrong_result_count = 0; // Ok results that don't hold kResultCount labels
    size_t invisible_labels = 0; // Returned labels the version should not see
    size_t repeated_labels = 0; // Labels returned twice in one result
    size_t exact_hits = 0; // Returned labels no farther than the exact boundary
};

// Check one Ok result against the visibility rule and the exact neighbors
static void tally_result(const Results &results, const std::vector<float> &vectors,
                         const float *query, size_t version, bool with_deletions, Tally &tally) {
    if (results.size() != kResultCount) {
        tally.wrong_result_count++;
    }
    const float boundary = exact_boundary_distance(vectors, query, version, with_deletions);
    for (size_t i = 0; i < results.size(); i++) {
        const hnswlib::labeltype label = results[i].second;
        if (!is_visible(label, version, with_deletions)) {
            tally.invisible_labels++;
        }
        for (size_t j = 0; j < i; j++) {
            if (results[j].second == label) {
                tally.repeated_labels++;
            }
        }
        if (results[i].first <= boundary) {
            tally.exact_hits++;
        }
    }
}

// Build the full index and compare every version of it with a reference built up to that version
static void run_case(bool with_deletions) {
    std::cout << "CASE: " << (with_deletions ? "insertions and deletions" : "insertions only")
              << "\n";

    const std::vector<float> vectors = make_vectors(kVectorCount, 20261129);
    const std::vector<float> queries = make_vectors(kQueryCount, 1129);

    hnswlib::L2Space space(kDimensions);
    Index full(&space, kVectorCount, kConstructionM, kEfConstruction, kConstructionSeed);
    apply_batches(full, vectors, kBatchCount - 1, with_deletions);
    full.setEf(kSearchEf);

    const size_t minimum_valid_version = full.minimum_valid_version_;
    Tally tally;

    for (size_t version = 0; version < kBatchCount; version++) {
        // The reference holds only the batches up to this version, so it reads every list in place
        Index reference(&space, kVectorCount, kConstructionM, kEfConstruction, kConstructionSeed);
        apply_batches(reference, vectors, version, with_deletions);
        reference.setEf(kSearchEf);

        for (size_t query_number = 0; query_number < kQueryCount; query_number++) {
            const float *query = &queries[query_number * kDimensions];
            hnswlib::QueryStatus status;
            const Results results =
                full.searchKnnCloserFirst(query, kResultCount, &status, nullptr, version);

            if (status == hnswlib::QueryStatus::ExpiredVersion) {
                if (!results.empty()) {
                    tally.expired_with_results++;
                }
                if (version < minimum_valid_version) {
                    tally.expired_below_minimum++;
                } else {
                    tally.expired_at_kept_version++;
                }
                continue;
            }

            tally.answered++;
            hnswlib::QueryStatus reference_status;
            const Results expected = reference.searchKnnCloserFirst(
                query, kResultCount, &reference_status, nullptr, version);
            if (reference_status != hnswlib::QueryStatus::Ok || results != expected) {
                tally.differs_from_reference++;
            }
            tally_result(results, vectors, query, version, with_deletions, tally);
        }
    }

    require_true(
        tally.differs_from_reference == 0,
        "every answered query returns exactly the results of an index built up to its version");
    require_true(tally.invisible_labels == 0,
                 "no query returns a label inserted after its version or deleted by its version");
    require_true(tally.repeated_labels == 0 && tally.wrong_result_count == 0,
                 "every answered query returns ten different labels");
    require_true(tally.expired_at_kept_version == 0,
                 "every version at or above the minimum valid version answers");
    require_true(tally.expired_with_results == 0, "an expired query returns no result");
    const double recall =
        static_cast<double>(tally.exact_hits) / static_cast<double>(tally.answered * kResultCount);
    std::cout << "INFO: " << tally.answered << " answered, " << tally.expired_below_minimum
              << " expired, minimum valid version " << minimum_valid_version << ", recall "
              << recall << "\n";
    require_true(tally.answered > 0 && recall >= kMinimumRecall,
                 "answered queries reach recall 0.9 against exact neighbors at their version");

    if (Index::MAX_VERSIONS >= kBatchCount) {
        // Each list can keep the state of every batch, so nothing may be dropped
        require_true(minimum_valid_version == 0 && tally.expired_below_minimum == 0,
                     "an index that can keep every version answers every version");
    } else {
        // A list keeps its newest MAX_VERSIONS states, so the newest MAX_VERSIONS batches always
        // answer. With five later batches of 200 insertions, some list has dropped a state
        require_true(
            minimum_valid_version > 0 && minimum_valid_version <= kBatchCount - Index::MAX_VERSIONS,
            "dropped states raise the minimum valid version, and the newest versions stay valid");
        require_true(tally.expired_below_minimum > 0,
                     "a query that needs a dropped state reports ExpiredVersion");
    }
}

// Runs the case without deletions and then the case with them.
int main() {
    // Run each case so the assertion output shows which behavior failed
    run_case(false);
    run_case(true);
    return 0;
}
