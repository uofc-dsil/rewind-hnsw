// Edge cases of version IDs through the public calls, on graphs of two to five nodes
//
// This file contains five independent cases
//
// 1. Two vector replacements of one label in one version leave one visible node per version
// 2. A label deleted and reinserted in one version returns its new vector from that version on,
//    and a second deletion in that version hides it again
// 3. A label inserted and deleted in one version is never returned
// 4. An index whose first batch has a version ID above 0 answers from that version on, and a query
//    at an earlier version reports ExpiredVersion
// 5. Below the minimum valid version, a relaxed index still answers a query whose lists kept that
//    version, and a strict index refuses it
//
// CMake fixes HNSW_MAX_VERSIONS=3 for this file, which case 5 relies on
// Every vector has one dimension, so a squared distance names the vector a result came from

#include "../../hnswlib/hnswlib.h"
#include <cstdlib>
#include <iostream>
#include <utility>
#include <vector>

typedef hnswlib::HierarchicalNSW<float> Index;
typedef std::vector<std::pair<float, hnswlib::labeltype>> Results;

// Prints each assertion result and exits immediately when a regression is found
static void require_true(bool expression, const char *message) {
    std::cout << (expression ? "PASS: " : "FAIL: ") << message << "\n";
    if (!expression) {
        std::exit(1);
    }
}

// Build a small index whose nodes all stay on level 0, so every case has the same simple
// graph shape
static void prepare_index(Index &index) {
    index.mult_ = 0.0;
    index.setEf(16);
}

// Return every result of a query at one version, closest first
static Results search(const Index &index, float query, size_t version,
                      hnswlib::QueryStatus &status) {
    const size_t more_than_every_node = 8;
    return index.searchKnnCloserFirst(&query, more_than_every_node, &status, nullptr, version);
}

// Count how often a label appears in a result
static size_t count_label(const Results &results, hnswlib::labeltype label) {
    size_t count = 0;
    for (const std::pair<float, hnswlib::labeltype> &result : results) {
        if (result.second == label) {
            count++;
        }
    }
    return count;
}

// Whether a result holds this label exactly once, at this squared distance
static bool has_label_once_at(const Results &results, hnswlib::labeltype label,
                              float squared_distance) {
    if (count_label(results, label) != 1) {
        return false;
    }
    for (const std::pair<float, hnswlib::labeltype> &result : results) {
        if (result.second == label) {
            return result.first == squared_distance;
        }
    }
    return false;
}

// Whether any result of any label lies at this squared distance
static bool has_distance(const Results &results, float squared_distance) {
    for (const std::pair<float, hnswlib::labeltype> &result : results) {
        if (result.first == squared_distance) {
            return true;
        }
    }
    return false;
}

// Example:
//   Version 0 inserts label 42 at 0 and label 99 at 100
//   Version 1 replaces label 42 with 10 and then with 20
//   Version 0 still returns 0, version 1 returns only 20, and 10 is never returned
static void test_two_replacements_in_one_version() {
    hnswlib::L2Space space(1);
    Index index(&space, 8, 2, 10, 100);
    prepare_index(index);

    const hnswlib::labeltype replaced_label = 42;
    const hnswlib::labeltype anchor_label = 99;
    const float original = 0.0f;
    const float anchor = 100.0f;
    const float first_replacement = 10.0f;
    const float second_replacement = 20.0f;
    const float third_replacement = 30.0f;

    index.addPoint(&original, replaced_label, false, 0);
    index.addPoint(&anchor, anchor_label, false, 0);
    index.addPoint(&first_replacement, replaced_label, false, 1);
    index.addPoint(&second_replacement, replaced_label, false, 1);

    // Each replacement takes one more physical node and retires the node before it
    require_true(index.getCurrentElementCount() == 4,
                 "two replacements in one version add two physical nodes");
    require_true(index.label_lookup_.size() == 2,
                 "two replacements in one version leave each label mapped once");
    require_true(index.getDeletedCount() == 2,
                 "two replacements in one version retire the original and the first replacement");

    // Query from the original position, so squared distances are 0, 100, 400 and 10000
    hnswlib::QueryStatus status;
    Results at_version_0 = search(index, original, 0, status);
    require_true(status == hnswlib::QueryStatus::Ok && at_version_0.size() == 2,
                 "version 0 returns its two labels after the replacements");
    require_true(has_label_once_at(at_version_0, replaced_label, 0.0f),
                 "version 0 returns the replaced label once, with its original vector");

    Results at_version_1 = search(index, original, 1, status);
    require_true(status == hnswlib::QueryStatus::Ok && at_version_1.size() == 2,
                 "version 1 returns two labels, not one result for each physical node");
    require_true(has_label_once_at(at_version_1, replaced_label, 400.0f),
                 "version 1 returns the replaced label once, with the second replacement");
    require_true(has_label_once_at(at_version_1, anchor_label, 10000.0f),
                 "version 1 still returns the label that was not replaced");

    // The first replacement was created and retired in version 1, so no version may return it
    for (size_t version = 0; version <= 2; version++) {
        Results results = search(index, original, version, status);
        require_true(status == hnswlib::QueryStatus::Ok && !has_distance(results, 100.0f),
                     "the first replacement of the version is never returned");
    }

    // A replacement in a later version leaves the answer of version 1 as it was
    index.addPoint(&third_replacement, replaced_label, false, 2);
    Results at_version_1_again = search(index, original, 1, status);
    require_true(status == hnswlib::QueryStatus::Ok &&
                     has_label_once_at(at_version_1_again, replaced_label, 400.0f),
                 "version 1 keeps the second replacement after a replacement in version 2");
    Results at_version_2 = search(index, original, 2, status);
    require_true(status == hnswlib::QueryStatus::Ok &&
                     has_label_once_at(at_version_2, replaced_label, 900.0f),
                 "version 2 returns the replacement made in version 2");
}

// Example:
//   Version 0 inserts label 7 at 0 and label 99 at 100
//   Version 1 deletes label 7, inserts it again at 5, and deletes it again
//   Version 2 inserts label 7 at 6
static void test_delete_then_reinsert_in_one_version() {
    hnswlib::L2Space space(1);
    Index index(&space, 8, 2, 10, 100);
    prepare_index(index);

    const hnswlib::labeltype cycled_label = 7;
    const hnswlib::labeltype anchor_label = 99;
    const float original = 0.0f;
    const float anchor = 100.0f;
    const float reinserted = 5.0f;
    const float reinserted_later = 6.0f;

    index.addPoint(&original, cycled_label, false, 0);
    index.addPoint(&anchor, anchor_label, false, 0);
    const hnswlib::tableint original_node = index.label_lookup_.at(cycled_label);

    index.markDelete(cycled_label, 1);
    index.addPoint(&reinserted, cycled_label, false, 1);
    const hnswlib::tableint reinserted_node = index.label_lookup_.at(cycled_label);

    // The reinsertion adds a node and leaves the deleted node retired at the version of
    // its deletion
    require_true(reinserted_node != original_node && index.getCurrentElementCount() == 3,
                 "a reinsertion in the version of the deletion adds a physical node");
    require_true(!index.isMarkedDeleted(original_node, 0) &&
                     index.isMarkedDeleted(original_node, 1),
                 "the deleted node stays retired from the version of its deletion");
    require_true(!index.isMarkedDeleted(reinserted_node) && index.getDeletedCount() == 1,
                 "the reinserted node is live and the deleted count is unchanged");

    hnswlib::QueryStatus status;
    Results at_version_0 = search(index, original, 0, status);
    require_true(status == hnswlib::QueryStatus::Ok &&
                     has_label_once_at(at_version_0, cycled_label, 0.0f),
                 "version 0 returns the label with its original vector after the reinsertion");
    Results at_version_1 = search(index, original, 1, status);
    require_true(status == hnswlib::QueryStatus::Ok &&
                     has_label_once_at(at_version_1, cycled_label, 25.0f),
                 "version 1 returns the label once, with the reinserted vector");
    require_true(at_version_1.size() == 2, "version 1 returns one result for each live label");

    // A second deletion in the same version retires the reinserted node, which then was
    // never visible
    index.markDelete(cycled_label, 1);
    require_true(index.getDeletedCount() == 2,
                 "a second deletion in the same version retires the reinserted node");
    Results after_second_delete = search(index, original, 1, status);
    require_true(status == hnswlib::QueryStatus::Ok &&
                     count_label(after_second_delete, cycled_label) == 0,
                 "version 1 no longer returns the label after the second deletion");
    require_true(has_label_once_at(after_second_delete, anchor_label, 10000.0f),
                 "version 1 still returns the label that was never deleted");
    Results version_0_after_second_delete = search(index, original, 0, status);
    require_true(status == hnswlib::QueryStatus::Ok &&
                     has_label_once_at(version_0_after_second_delete, cycled_label, 0.0f),
                 "version 0 still returns the label after the second deletion");
    for (size_t version = 0; version <= 2; version++) {
        Results results = search(index, original, version, status);
        require_true(status == hnswlib::QueryStatus::Ok && !has_distance(results, 25.0f),
                     "the vector reinserted and deleted in one version is never returned");
    }

    // A reinsertion in the next version brings the label back from that version on only
    index.addPoint(&reinserted_later, cycled_label, false, 2);
    Results at_version_2 = search(index, original, 2, status);
    require_true(status == hnswlib::QueryStatus::Ok &&
                     has_label_once_at(at_version_2, cycled_label, 36.0f),
                 "version 2 returns the label with the vector inserted in version 2");
    Results version_1_after_version_2 = search(index, original, 1, status);
    require_true(status == hnswlib::QueryStatus::Ok &&
                     count_label(version_1_after_version_2, cycled_label) == 0,
                 "version 1 still omits the label after the reinsertion in version 2");
}

// Example:
//   Version 0 inserts labels 1 and 2
//   Version 1 inserts label 3 and deletes it
//   Version 2 inserts label 3 again
static void test_insert_and_delete_in_one_version() {
    hnswlib::L2Space space(1);
    Index index(&space, 8, 2, 10, 100);
    prepare_index(index);

    const hnswlib::labeltype short_lived_label = 3;
    const float first = 0.0f;
    const float second = 100.0f;
    const float short_lived = 50.0f;
    const float inserted_later = 60.0f;

    index.addPoint(&first, 1, false, 0);
    index.addPoint(&second, 2, false, 0);
    index.addPoint(&short_lived, short_lived_label, false, 1);
    index.markDelete(short_lived_label, 1);

    require_true(index.getCurrentElementCount() == 3 && index.getDeletedCount() == 1,
                 "a label inserted and deleted in one version keeps its physical node");

    // Its node was created at version 1 and retired at version 1, so no version sees the label
    hnswlib::QueryStatus status;
    for (size_t version = 0; version <= 2; version++) {
        Results results = search(index, first, version, status);
        require_true(status == hnswlib::QueryStatus::Ok && results.size() == 2,
                     "each version returns the two labels of version 0");
        require_true(count_label(results, short_lived_label) == 0,
                     "a label inserted and deleted in one version is not returned");
    }

    // Inserting the label again in the next version makes it visible from that version on only
    index.addPoint(&inserted_later, short_lived_label, false, 2);
    Results at_version_2 = search(index, first, 2, status);
    require_true(status == hnswlib::QueryStatus::Ok &&
                     has_label_once_at(at_version_2, short_lived_label, 3600.0f),
                 "version 2 returns the label with the vector inserted in version 2");
    Results at_version_1 = search(index, first, 1, status);
    require_true(status == hnswlib::QueryStatus::Ok &&
                     count_label(at_version_1, short_lived_label) == 0,
                 "version 1 still omits the label after the insertion in version 2");
}

// Example:
//   The first batch has version 5 and inserts labels 1 and 2
//   The second batch has version 7 and inserts label 3
//   Versions 5 and 6 return labels 1 and 2, version 7 returns all three, and version 4
//   reports ExpiredVersion
static void run_first_batch_above_version_zero(bool strict_snapshot_consistency) {
    hnswlib::L2Space space(1);
    Index index(&space, 8, 2, 10, 100, false, strict_snapshot_consistency);
    prepare_index(index);

    const float first = 0.0f;
    const float second = 10.0f;
    const float third = 5.0f;

    // An empty index has no version to miss, so any version answers Ok with no result
    hnswlib::QueryStatus status = hnswlib::QueryStatus::ExpiredVersion;
    Results from_empty_index = search(index, first, 3, status);
    require_true(status == hnswlib::QueryStatus::Ok && from_empty_index.empty(),
                 "an empty index answers Ok with no result");

    index.addPoint(&first, 1, false, 5);
    index.addPoint(&second, 2, false, 5);

    Results at_version_5 = search(index, first, 5, status);
    require_true(status == hnswlib::QueryStatus::Ok && at_version_5.size() == 2,
                 "the version of the first batch returns the labels of that batch");
    Results at_version_9 = search(index, first, 9, status);
    require_true(status == hnswlib::QueryStatus::Ok && at_version_9.size() == 2,
                 "a version after the last batch returns the most recent state");

    // No state exists before the first batch. The index reports that as ExpiredVersion, also for
    // version 0, which is what a query that leaves out its version asks for
    Results at_version_4 = search(index, first, 4, status);
    require_true(status == hnswlib::QueryStatus::ExpiredVersion && at_version_4.empty(),
                 "the version before the first batch reports ExpiredVersion with no result");
    Results at_version_0 = search(index, first, 0, status);
    require_true(status == hnswlib::QueryStatus::ExpiredVersion && at_version_0.empty(),
                 "version 0 reports ExpiredVersion when the first batch has a later version");
    require_true(index.minimum_valid_version_ == 0,
                 "a first batch above version 0 doesn't raise the minimum valid version");

    // The second batch skips version 6, which must keep answering with the state of version 5
    index.addPoint(&third, 3, false, 7);
    Results version_5_after_second_batch = search(index, first, 5, status);
    require_true(status == hnswlib::QueryStatus::Ok && version_5_after_second_batch.size() == 2 &&
                     count_label(version_5_after_second_batch, 3) == 0,
                 "the first version still returns only its own labels after the second batch");
    Results at_version_6 = search(index, first, 6, status);
    require_true(status == hnswlib::QueryStatus::Ok && at_version_6.size() == 2 &&
                     count_label(at_version_6, 3) == 0,
                 "a version between two batches returns the state of the earlier batch");
    Results at_version_7 = search(index, first, 7, status);
    require_true(status == hnswlib::QueryStatus::Ok && at_version_7.size() == 3 &&
                     has_label_once_at(at_version_7, 3, 25.0f),
                 "the version of the second batch returns the labels of both batches");
    Results version_4_after_second_batch = search(index, first, 4, status);
    require_true(
        status == hnswlib::QueryStatus::ExpiredVersion && version_4_after_second_batch.empty(),
        "the version before the first batch still reports ExpiredVersion after the second batch");
}

// Case 4 on a relaxed index and on a strict index.
static void test_first_batch_above_version_zero() {
    // Relaxed and strict indexes agree here, because nothing was dropped
    run_first_batch_above_version_zero(false);
    run_first_batch_above_version_zero(true);
}

// Example:
//   Version 0 inserts label 1 at 0 and label 2 at 100
//   Versions 1, 2 and 3 each insert one label beside label 2, so the list of label 2 changes in
//   three later versions and drops its state of version 0, which raises the minimum valid
//   version to 1
//   A query at version 0 that reads only the list of label 1 answers on a relaxed index
//   A strict index refuses it
static void run_version_below_minimum(bool strict_snapshot_consistency) {
    hnswlib::L2Space space(1);
    // One link per new node, so each later insertion links to label 2 alone and leaves the list of
    // label 1 as it was
    const size_t links_per_new_node = 1;
    Index index(&space, 8, links_per_new_node, 10, 100, false, strict_snapshot_consistency);
    index.mult_ = 0.0;

    const float quiet = 0.0f;
    const float busy = 100.0f;
    const float beside_busy[] = {101.0f, 99.5f, 100.25f};

    index.addPoint(&quiet, 1, false, 0);
    index.addPoint(&busy, 2, false, 0);
    for (size_t version = 1; version <= 3; version++) {
        index.addPoint(&beside_busy[version - 1], 2 + version, false, version);
    }
    require_true(index.minimum_valid_version_ == 1,
                 "a list changed in three later versions drops version 0 and raises the minimum "
                 "valid version to 1");

    // A search width of 1 stops at label 1, so this query reads no list that dropped a state
    index.setEf(1);
    hnswlib::QueryStatus status;
    const Results at_version_0 = index.searchKnnCloserFirst(&quiet, 1, &status, nullptr, 0);
    if (strict_snapshot_consistency) {
        require_true(status == hnswlib::QueryStatus::ExpiredVersion && at_version_0.empty(),
                     "a strict index refuses a version below the minimum valid version");
    } else {
        require_true(status == hnswlib::QueryStatus::Ok && has_label_once_at(at_version_0, 1, 0.0f),
                     "a relaxed index answers a version below the minimum valid version from lists "
                     "that kept it");
    }

    // A wider query at version 0 reaches the list of label 2, which no longer has that state
    index.setEf(16);
    const Results needs_dropped_state = search(index, busy, 0, status);
    require_true(status == hnswlib::QueryStatus::ExpiredVersion && needs_dropped_state.empty(),
                 "a query that needs the dropped state reports ExpiredVersion with no result");

    // The minimum valid version itself answers in both modes, with the three labels it had
    const Results at_version_1 = search(index, quiet, 1, status);
    require_true(status == hnswlib::QueryStatus::Ok && at_version_1.size() == 3,
                 "the minimum valid version answers with the labels of versions 0 and 1");
}

// Case 5 on a relaxed index and on a strict index, which differ at version 0.
static void test_version_below_minimum() {
    run_version_below_minimum(false);
    run_version_below_minimum(true);
}

// Runs the five cases of the comment at the top of this file.
int main() {
    // Run each example so the assertion output shows which behavior failed
    test_two_replacements_in_one_version();
    test_delete_then_reinsert_in_one_version();
    test_insert_and_delete_in_one_version();
    test_first_batch_above_version_zero();
    test_version_below_minimum();
    return 0;
}
