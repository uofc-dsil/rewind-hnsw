<!-- Modified from hnswlib (https://github.com/nmslib/hnswlib, commit c1b9b79a) for Rewind-HNSW by Kaisong Huang and Victor Shea, 2025 to 2026. -->
# Parameters

These are the settings a user chooses for Rewind-HNSW, with their defaults in `hnswlib/hnswalg.h`. The explanations of `M`, `ef_construction` and `ef` come from hnswlib and still hold here.

## Compile time

* `HNSW_MAX_VERSIONS` is the number of states each adjacency list keeps, from 1 to 32768. The default is 3. A list keeps its most recent state in the node and up to `HNSW_MAX_VERSIONS - 1` earlier states as reverse deltas, and a full list drops its oldest reverse delta. An update in a later version takes one of these states even when it leaves the neighbors the same. The index also keeps up to `HNSW_MAX_VERSIONS - 1` earlier entry points, one for each version in which the top of the graph changed. With 1, a list keeps no earlier state. The paper's Evaluation section retains every version, which a value at least as large as the number of versions also does. Pass it as `-DHNSW_MAX_VERSIONS=20` to CMake or to the compiler, with one value for the whole program.
* `HNSW_ENABLE_METRICS` is 1 by default, and the index then counts the adjacency lists its queries read and their summed lengths, in `metric_hops` and `metric_distance_computations`. Pass `-DHNSW_ENABLE_METRICS=0` to the compiler, or `-DHNSW_ENABLE_METRICS=OFF` to CMake, to turn the counting off.

## Constructor

`HierarchicalNSW<float>(space, max_elements, M = 16, ef_construction = 200, random_seed = 100, allow_replace_deleted = false, strict_snapshot_consistency = false)`

* `space` sets the distance and the dimension, for example `hnswlib::L2Space(dim)` or `hnswlib::InnerProductSpace(dim)`.
* `max_elements` is the capacity in physical nodes. Every new label takes one node, every vector replacement takes one more, and a deleted node keeps its place. An insertion beyond the capacity throws. `resizeIndex(new_max_elements)` raises it later.
* `M` is the number of bidirectional links created for every new element during construction, and level 0 allows `2 * M`. Higher `M` works better on data with high intrinsic dimensionality or for high recall, and lower `M` works better on data with low intrinsic dimensionality or for low recall. 12 to 48 suits most uses. `M` is at most 127, and a larger value throws, because a reverse delta stores each list position in one byte. `M` also sets the size of a node. A level 0 node takes `36 + 8M + 4 * dim` bytes for float vectors, and the reverse deltas are allocated outside the node when a later version first updates a list, changed or not.
* `ef_construction` has the same meaning as `ef`, applied to construction. A larger value builds more slowly and gives a better graph, up to a point where it stops helping. Values below `M` are raised to `M`.
* `random_seed` seeds the random levels. The same seed and the same insertion order from one thread give the same graph.
* `allow_replace_deleted` must stay false, though the constructor accepts true. hnswlib's reuse of deleted elements is not supported, and a deletion here is versioned instead (see Versions).
* `strict_snapshot_consistency` decides how old versions fail. With false, a query at an old version runs and reports an expired status only if it needs a state that a list has dropped. With true, a query below the oldest version that every list still keeps is refused at once. The index raises that boundary whenever a list or the entry point history drops a state, and `advanceMinimumValidVersion(version)` raises it by hand.

`saveIndex(path)` writes the index with its retained states, entry points and deletions, and reports no failed write. `HierarchicalNSW<float>(space, path, false, max_elements, false, strict_snapshot_consistency)` loads it in a program compiled with the same `HNSW_MAX_VERSIONS`, with the same space. The load verifies neither, nor the file length, so a mismatched or cut-off file can load and then crash. Its `max_elements` sets the capacity, and 0 or a value below the saved number of nodes keeps the saved one. The consistency mode is not saved, and `ef` resets to 10 on load.

## Versions and threads

* A version is a batch ID. Every call of a batch carries the same ID, the IDs never decrease, and a batch is complete before a query names its version. The index does not check this order. A deletion at an older version changes what every version from it on returns, and an insertion at one can throw after it has changed the graph, or crash.
* `addPoint(data, label, false, version)` inserts a new label at `version`. Pass `false`, not an integer, which selects an internal overload without the per-label lock. On a label already in the index it replaces the vector. The replacement adds a new physical node and retires the earlier one at `version`, and queries at earlier versions still return the earlier vector.
* `markDelete(label, version)` deletes a label. Its node stays in the graph, queries at `version` or later no longer return it, and queries at earlier versions still do. A label that is unknown or already deleted throws. `addPoint` on a deleted label brings it back with the new vector from that version on, and `unmarkDelete` is not supported.
* `searchKnn(query, k, &status, filter, version)` searches the graph as it stood at the target `version`. Pass the version on every call, also of `addPoint`, since the default is version 0. A query on the most recent version passes the ID of the last batch.
* `status` is set to `QueryStatus::Ok`, or to `QueryStatus::ExpiredVersion` when the query needs a state that is no longer kept. An expired query returns no results. A version before the first batch also reports `ExpiredVersion`.
* The insertions of one batch may run on several threads, as may queries on completed versions. Batches must not overlap, and no query may name a version whose batch is still running. Answering queries while a later batch is running is left to future work in the paper, though the test suite includes two tests with one reader and one writer.
* `saveIndex`, `loadIndex`, `resizeIndex` and `setEf` must run alone, and a filter or stop condition must not call the index. A failed allocation inside `addPoint` is not rolled back, so discard the index after one.

## Query time

* `ef` is the size of the dynamic candidate list during search, set with `setEf(ef)`. The default is 10. Higher `ef` gives more accurate and slower search, and values between `k` and the number of elements are useful. A value below `k` counts as `k`.
* `k` is the number of nearest neighbors returned. The result holds fewer when the target version has fewer reachable points. `searchKnn` returns the farthest first, and `searchKnnCloserFirst` takes the same arguments and returns the closest first.
* `filter` is an optional `hnswlib::BaseFilterFunctor` that accepts or rejects labels during the search, as in `examples/cpp/example_filter.cpp`. Pass `nullptr` for none.
* `searchStopConditionClosest(query, stop_condition, &status, filter, version)` searches until a stop condition from `hnswlib/stop_condition.h` ends it, with the same status and version arguments. `examples/cpp/example_epsilon_search.cpp` and `examples/cpp/example_multivector_search.cpp` show the two conditions.
