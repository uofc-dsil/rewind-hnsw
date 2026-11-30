# Test guide

The sanity tests check Rewind-HNSW's mechanisms on small graphs built in the test code. They are 78 CTest cases and need no external data. This page covers how to run them and what they check.

## Running the tests

Build with assertions on, as in the [quick start](../../README.md#quick-start), and run from the build directory. CTest must be on `PATH`. A build with `NDEBUG` skips the graph integrity checks, which then print SKIP.

```bash
(cd build && ./main --sanity)                                         # all sanity tests
(cd build && ctest -R '^immutable_update_test$' --output-on-failure)  # one test
(cd build && ctest -N -L sanity)                                      # list the tests
```

`./main` without an argument runs the sanity tests as well.

The 13 smoke runs of the [benchmark folder](../../benchmark/README.md) are CTest cases too, off by default. Configure with `-DHNSW_SMOKE_TESTS=ON`, and with `-DPython3_EXECUTABLE=<python3>` when the Python that has numpy is not the one CMake finds, and `(cd build && ctest -L smoke)` runs them. They need git, and network access on the first run. A smoke case passes when its run finishes. It checks no measured value.

## What the suite covers

* Reverse deltas. A changed adjacency list retains its earlier states, a list that changes twice in one batch keeps one reverse delta, and every retained state still reconstructs after save and load (`history_ring_test`, `same_version_history_test`).
* Historical queries. A query starts from the entry point of its target version, reads stored lists in place and reconstructs earlier ones (`history_query_test`, `versioned_entry_point_test`). On 1,200 random vectors inserted in six batches, with and without deletions, a query at each version returns exactly what an index built up to that version returns (`historical_results_test`).
* Vector replacement. A replacement adds a new physical node, and each version returns the node that was current for it (`immutable_update_test`).
* Deletion. A deleted label is returned before its retirement version and excluded from that version on, while its node stays traversable (`versioned_deletion_test`).
* Version edge cases. Two replacements of one label in one version, a label deleted and reinserted in one version, a label inserted and deleted in one version, a first batch whose version is above 0, and a version below the oldest one every list keeps, in relaxed and strict mode (`version_edge_cases_test`).
* Dropped states. When a list drops its oldest reverse delta, a query that needs it reports `ExpiredVersion`, and later versions still answer (`expired_version_test`, `history_query_test`, and `historical_results_test` built to keep three states).
* Memory handling. The per-thread temporary buffers are freed once, and a failed allocation while one list's history is prepared leaves that list and its history unchanged (`scratch_buffer_test` and `history_allocation_failure_test`).

The tests are compiled with fixed values of `HNSW_MAX_VERSIONS`, from 1 to 512, set in the top level [CMakeLists.txt](../../CMakeLists.txt), and the value passed to `cmake` leaves them unchanged. 56 of the cases run `history_query_test` on a build copy of `hnswalg.h` in which CMake inserts observation hooks. The other cases run the header as released.

## What the suite does not cover

* Several writers, or more than one reader beside a writer. Two tests run one reader thread beside one writer thread (`versioned_deletion_test` and the eviction cases of `history_query_test`).
* A failed allocation inside `addPoint`, which is not rolled back.
* Loading a cut-off file, or a file saved with another `HNSW_MAX_VERSIONS`.
* An insertion or deletion at an older version, and `HNSW_MAX_VERSIONS` above 512.
* Machines other than x86-64. The packed node layout reads fields at unaligned addresses and assumes little-endian byte order.

## Other programs

The place to measure Rewind-HNSW is the [benchmark folder](../../benchmark/README.md). The remaining test files in this folder come from hnswlib. Neither `main` nor CTest runs them.
