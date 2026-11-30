# Benchmark

The benchmark code and scripts for the experiments of the Rewind-HNSW paper. One command runs an experiment end to end. It fetches [hnswlib](https://github.com/nmslib/hnswlib) and [TANNS](https://github.com/BUAA-BDA/TimestampGraph) at pinned commits, changes neither, builds the benchmark driver, prepares the data, runs every system and writes the measurements as a text table.

## Quick start

You need git, CMake 3.18 or newer, Make, a C++20 compiler (GCC 11 or newer) and Python 3.10.12, 3.11.4 or newer with numpy. GloVe also needs h5py. `python3 -m pip install numpy h5py` installs both. The paper's runs used Python 3.10.12 with numpy 1.26.4 and h5py 3.11.0, the only packages installed.

```sh
cd benchmark
python3 run.py latency-most-recent --smoke   # a minute or two, on a small synthetic dataset
python3 run.py latency-most-recent           # the full experiment
```

* `run.py` takes any experiment named below and writes `results/<experiment>/results.txt`, or `results/<experiment>-smoke/results.txt` with `--smoke`.
* A preparation step whose output is already there is skipped. The driver is compiled again when its code or a compiler flag has changed. To redo a step, delete its folder in `benchmark/` (`.deps`, `bin`, `data` or `work`).
* `--threads N` sets the build threads of Rewind-HNSW and hnswlib. Both TANNS variants always build on one thread.
* To pin a run to cores or a memory node, start it under `taskset` or `numactl`.

The table gives the approximate disk space of each dataset. Each workload in `work/` hardlinks `base.fvecs` and `queries.fvecs` from `data/` (falling back to a symlink if needed), so additional workloads add only small metadata files (`ops.tsv`, `requests.tsv`, and `gt.tsv`).

| Dataset | Download | Kept in `data/` |
|---|---|---|
| BIGANN 1M / 5M / 10M (5M and 10M for `larger-datasets` only) | about 0.1 GB for 1M; about 0.9 GB once for 10M (smaller sizes cut from it) | 0.52 GB / 2.6 GB / 5.2 GB |
| DEEP 1M | 0.38 GB | 0.39 GB |
| GIST 1M | 2.6 GB | about 12 GB: the archive, its unpacked files and the base vectors |
| GloVe 1M | 0.92 GB | 1.8 GB: the downloaded file and the base vectors |

## What a run measures

* Each dataset is inserted in equal batches, and each batch is one version. A query names a target version and sees the vectors inserted up to that version and not deleted by then.
* The vectors are the first `n` of each public base file, for DEEP `base.10M.fbin`. GloVe is normalized to unit length.
* Naive versioning builds the index of each version from the vectors visible at it, without the deleted ones.
* Indexes build on one thread. Queries then run one at a time on one thread, each timed alone, after one untimed pass.
* TANNS and compressed TANNS are compiled with TANNS's release flags. Rewind-HNSW and naive versioning share the flags `-O3 -march=native`, which their identical results rely on.
* `recall` is recall@10 against exact ground truth over all queries of a row, with ties at the tenth neighbor counted, `mean_us` the mean query time in microseconds, `build_s` the build time in seconds and `index_bytes` the resident memory after the build minus that after reading the input files, read from `/proc`.
* Every experiment runs at fixed search widths (`ef`), those of the paper's results. A system's recall 0.99 width is the width at which it first reached recall 0.99 in the paper's runs.
* The numbers in the paper were obtained using an Intel Xeon Gold 6342 server with 48 physical cores and 256 GB of memory, with GCC 11.4.0 on Ubuntu 22.04.3. Results may vary on different hardware and compilers. Recall at a given width can differ slightly, which the `recall` column shows.

## Experiments

Each experiment is one entry of `experiments.json`. All of them back the Evaluation section of the paper, and the Introduction also quotes numbers from the first two and from `memory`. Unless stated otherwise, an experiment retains 20 versions of a dataset with 1M vectors and runs at each system's recall 0.99 width. Naive versioning is left out of `deletions-20`, `retained-versions-1000` and the two `larger-datasets` experiments, and `history-statistics` and `ablation` run Rewind-HNSW alone.

* `latency-most-recent` measures the latency of queries on the most recent version, on BIGANN, DEEP, GloVe and GIST.
* `latency-historical` measures the recall and latency of skewed (weighted toward recent versions by Zipf's law) and uniform queries over all versions, on the four datasets. Skewed queries also run at smaller and larger widths.
* `identical-results` checks whether naive versioning and Rewind-HNSW return the same ids for every uniform query on BIGANN and DEEP, at widths 110, 118 and 126 on one build thread. `differences.txt` counts the queries that differ.
* `memory` measures the memory usage of each system, and of a single-version HNSW index of the most recent version (`hnsw`), on the four datasets, at one small width.
* `history-statistics` runs no query and reports, for the history of Rewind-HNSW on the four datasets, the reverse deltas per adjacency list, the neighbors replaced per delta, the length of the restored lists, and the bytes of the packed deltas over those of whole copies. The bytes count delta records only, without each history's header, offset table and free space.
* `latency-by-target-version` measures latency at search width 160 by target version on BIGANN. Every query runs at each version.
* `deletions` measures latency, memory usage and build time on BIGANN with two versions, where version 1 inserts every vector, version 2 deletes 0 to 50% of them, and every query runs at both versions.
* `deletions-20` measures the latency of uniform queries on BIGANN, where each version from the second deletes 0%, 1% or 10% of the vectors visible at the version before.
* `retained-versions` measures the latency of skewed queries and memory usage on BIGANN at 10, 20, 50 and 100 versions.
* `retained-versions-1000` measures memory usage and the latency of uniform queries on BIGANN at 1,000 versions, at widths 110 to 120.
* `larger-datasets` measures memory usage and the latency of skewed queries on BIGANN with 1M, 5M and 10M vectors.
* `larger-datasets-uniform` measures the latency of uniform queries on BIGANN with 10M vectors.
* `ablation` runs the last stage of the ablation, which is Rewind-HNSW itself, with skewed queries on BIGANN. The earlier stages are not in this repository, and no experiment counts the lists a query reads in place.

## Settings

Change a value in `experiments.json`, or copy an entry under a new name to try another setting.

* `workloads` lists the workloads. Each has a `dataset` (`bigann`, `deep`, `glove` or `gist`), `n` vectors, `versions` (the number of equal insertion batches) and `queries` (`most-recent`, `skewed`, `uniform` or `every-version`).
* `efs` gives each system its search widths. The systems are `rewindhnsw`, `naive`, `hnsw` (single-version HNSW), `tanns` and `ctanns` (compressed TANNS), and a system that is not named does not run.
* `delete_percent` is the share of the vectors that version 2 deletes in a workload with two versions. `delete_percent_per_batch` is the share of the vectors visible at the version before that each later version deletes.
* `M`, `ef_construction` and `seed` are the index parameters, 16, 200 and 100 in the paper, and `threads` the build threads.
* `by_version` reports each target version on its own, numbered from 1, `history` reports what the history of Rewind-HNSW holds, and `save_ids` saves the ids each query returns.
