# Rewind-HNSW

Rewind-HNSW is a memory-efficient multi-version HNSW index. It stores each vector once in a physical node shared by all versions, keeps the most recent adjacency lists in the fixed-size node layout of hnswlib, and retains earlier adjacency lists as reverse deltas. A query names a target version and searches the graph as it stood at that version.

This repository, https://github.com/uofc-dsil/rewind-hnsw, is the code of the paper "Rewind-HNSW: Memory-Efficient Multi-Versioned Vector Index". It is a header-only C++20 library built on [hnswlib](https://github.com/nmslib/hnswlib). It runs on x86-64 Linux, tested on Ubuntu 22.04 with GCC 11.4.

## Quick start

You need CMake 3.18 or newer, Make, a C++20 compiler and CTest on `PATH`. The paper's setup is GCC 11.4 on Ubuntu 22.04.

```bash
git clone https://github.com/uofc-dsil/rewind-hnsw.git
cd rewind-hnsw
./quickstart.sh
```

[quickstart.sh](quickstart.sh) configures a Debug build in `build/`, compiles the tests and runs the sanity tests. It downloads nothing. Each step is commented there.

## Using the index

The index needs only the headers. The program below inserts one label in each of two batches and then queries both versions.

```cpp
#include "hnswlib/hnswlib.h"
#include <cstdio>

int main() {
    hnswlib::L2Space space(2);
    hnswlib::HierarchicalNSW<float> index(&space, 100);  // room for 100 physical nodes
    float a[] = {0, 0};
    float b[] = {1, 1};
    float query[] = {0.9f, 0.9f};
    index.addPoint(a, 1, false, 0);  // the batch of version 0 inserts label 1
    index.addPoint(b, 2, false, 1);  // the batch of version 1 inserts label 2
    hnswlib::QueryStatus status;
    for (size_t version : {1, 0}) {  // the last argument of a query is its target version
        auto hit = index.searchKnnCloserFirst(query, 1, &status, nullptr, version);
        std::printf("version %zu: label %zu\n", version, (size_t)hit[0].second);
    }
}
```

Saved as `example.cpp` in the repository root, it compiles with `g++ -std=c++20 -pthread -I. example.cpp -o example`. It prints label 2 for version 1 and label 1 for version 0, where label 2 did not exist yet.

What a user needs to know about the interface, with every setting and its limits in [ALGO_PARAMS.md](ALGO_PARAMS.md):

* Versions are batch IDs. Every call of a batch carries the same version ID, and the default is 0. The application supplies the IDs in increasing order and completes a batch before it queries that version. The index does not check this.
* A query names its target version in the last argument of `searchKnn`, `searchKnnCloserFirst` or `searchStopConditionClosest`. The default is 0, and a query on the most recent version passes the ID of the last batch.
* A vector replacement is `addPoint` on an existing label. It adds a new physical node and keeps the earlier one for the versions before it, and the capacity of the index counts physical nodes.
* A deletion is `markDelete(label, version)`. The node stays in the graph, and queries from that version on no longer return it.
* `M` is at most 127. A reverse delta stores each list position in one byte, and a list at level 0 holds up to 2M neighbors.
* `HNSW_MAX_VERSIONS` sets how many states each adjacency list keeps, the most recent one included. The default is 3 and the range is 1 to 32768. A full list drops its oldest reverse delta, and a query that needs a dropped state returns the status `ExpiredVersion`.

## Where things are

* `hnswlib/hnswalg.h` holds Rewind-HNSW in the class `HierarchicalNSW`. The node layout, the reverse deltas, the history of each list, and the versioned updates and queries are all there, with comments in the terms of the paper's Design section.
* `hnswlib/hnswlib.h` is the header to include. It declares the interface and `QueryStatus`.
* `examples/cpp` holds six short programs from hnswlib, all at version 0.
* `tests/cpp` holds the tests. They check the mechanisms of the index on small graphs, and `CMakeLists.txt` builds them.
* `benchmark` holds the code and scripts for the paper's experiments. They measure the recall, latency, memory usage and build time of Rewind-HNSW, TANNS, compressed TANNS and naive versioning.

## Tests and benchmark

* To test the index, run `./main --sanity` from the build directory. The sanity tests cover reverse deltas, historical queries, vector replacement, deletion, entry point history and dropped states. The [test guide](tests/cpp/README.md) explains how to run one test and what the suite covers.
* To benchmark the index, use the [benchmark folder](benchmark/README.md). One command there runs an experiment of the paper from start to finish, and its `--smoke` option runs the same steps on a small synthetic dataset. The paper's Evaluation uses BIGANN, DEEP, GIST and GloVe mainly at 1M vectors with 20 versions, against TANNS, compressed TANNS and naive versioning.

## License and citation

The changes to hnswlib and the new files are copyright 2025 to 2026 Kaisong Huang and Victor Shea. This code is released under the Apache License 2.0, in [LICENSE](LICENSE). It is built on [hnswlib](https://github.com/nmslib/hnswlib), which is also under Apache 2.0. Files we changed from hnswlib say so in their first line, as do four headers that are otherwise unchanged, and all files from hnswlib carry its license as given. To cite Rewind-HNSW, use [CITATION.cff](CITATION.cff) or the "Cite this repository" button on GitHub. For questions, open an issue or write to the corresponding author named in the paper.
