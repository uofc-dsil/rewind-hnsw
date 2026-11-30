"""Dataset downloads and workload generation for the benchmark driver.

Datasets: download() fetches public files and writes base.fvecs and queries.fvecs. cut_from_larger()
slices a smaller BIGANN or DEEP size from a larger prepared dataset.
Workloads: workload() generates a job directory for bench.cpp (base.fvecs, ops.tsv, queries.fvecs,
requests.tsv, gt.tsv).

Versions are equal insertion batches: batch b (0-based) ends at n * (b + 1) / versions. A query on
version v sees every vector inserted through batch v and not deleted by then. Query sets:
  most-recent    every query on the most recent version
  uniform        query i on version i mod versions, so the queries are spread evenly over the
                 versions
  skewed         weighted toward recent versions by Zipf's law: the count of a version is fixed,
                 proportional to 1 / (age + 1) with the most recent version at age 0, and a
                 shuffle with seed 2001 spreads the versions over the queries
  every-version  every query on every version, all of version 1 first, then version 2, up to the
                 last
Each query of most-recent, uniform and skewed is asked once. These are the query sets of the
paper's runs.
Deletions (two versions): version 1 inserts all n vectors, version 2 deletes a share of them chosen
with seed 1113000 + percent.
Deletions in each batch: from version 2 on, a version inserts its batch and then deletes a share of
the vectors visible at the version before, rounded to a whole number of vectors and chosen uniformly
at random with seed 1113000 + percent.
Ground truth: the exact squared distance of each request's 10th nearest visible vector, float64, by
explicit differences.
"""

import gzip
import os
import shutil
import struct
import sys
import tarfile
import urllib.request
from pathlib import Path

import numpy as np

# Recall is evaluated at K = 10 nearest neighbors.
K = 10

# Public dataset URLs: (base_url, query_url), with None when base and queries share one file.
SOURCES = {
    "bigann": (
        "ftp://ftp.irisa.fr/local/texmex/corpus/bigann_base.bvecs.gz",
        "ftp://ftp.irisa.fr/local/texmex/corpus/bigann_query.bvecs.gz",
    ),
    "gist": ("ftp://ftp.irisa.fr/local/texmex/corpus/gist.tar.gz", None),
    "deep": (
        # base.10M.fbin is not a prefix of base.1B.fbin
        "https://storage.yandexcloud.net/yandex-research/ann-datasets/DEEP/base.10M.fbin",
        "https://storage.yandexcloud.net/yandex-research/ann-datasets/DEEP/query.public.10K.fbin",
    ),
    "glove": ("http://ann-benchmarks.com/glove-200-angular.hdf5", None),
}
# Cap query sets at 10,000 queries for BIGANN, DEEP, and GloVe (GIST has 1,000 and uses all).
PUBLIC_QUERIES = 10000

# Synthetic dataset parameters for --smoke runs (fixed seed for repeatability).
TINY_DIMENSION = 16
TINY_QUERIES = 200
TINY_SEED = 7

# Binary header and element sizes for .bvecs and .fbin files.
BVECS_DIMENSION_BYTES = 4
FBIN_HEADER_BYTES = 8
FBIN_VALUE_BYTES = 4

# Seed for shuffling version assignments across queries in the skewed workload.
SKEWED_SEED = 2001
# Base seed for deletion workloads (adding the deletion percent gives a distinct, repeatable draw).
DELETION_SEED = 1113000
# Sentinel retirement version for vectors that are never deleted.
NEVER_DELETED = 1 << 40

# Extra candidates kept from the fast dot-product pass before exact L2 re-ranking, to guard
# against floating-point rounding near the K-th neighbor.
EXTRA_CANDIDATES = 20
# Target cap on the float64 distance matrix per query block (~2 GB at 2^28 doubles). Block size
# is clamped to [MIN_QUERIES_PER_BLOCK, MAX_QUERIES_PER_BLOCK] (exceeds 2 GB above ~33M vectors).
DISTANCE_BLOCK_VALUES = 1 << 28
MIN_QUERIES_PER_BLOCK = 8
MAX_QUERIES_PER_BLOCK = 256


def write_fvecs(path, vectors):
    """Writes a 2D float32 array to path in .fvecs format (4-byte int dim prefix per row),
    renaming from a temporary file so an interrupted write never leaves a partial file."""
    path = Path(path)
    vectors = np.ascontiguousarray(vectors, dtype=np.float32)
    count, dimension = vectors.shape
    rows = np.empty((count, dimension + 1), dtype=np.float32)
    rows[:, 0] = np.frombuffer(struct.pack("i", dimension), dtype=np.float32)[0]
    rows[:, 1:] = vectors
    tmp = path.with_name(path.name + ".tmp")
    rows.tofile(tmp)
    tmp.replace(path)


def _link_or_write_fvecs(source, destination, vectors):
    """Links destination to source when source already holds the exact same vectors, otherwise
    writes vectors to destination. Prefers a hardlink (so deleting data/ does not break work/)
    and falls back to a symlink, then writing."""
    if source.resolve() == destination.resolve():
        return
    expected_bytes = vectors.shape[0] * (vectors.shape[1] + 1) * 4
    if source.stat().st_size == expected_bytes:
        destination.unlink(missing_ok=True)
        try:
            os.link(source, destination)
            return
        except OSError:
            pass
        try:
            os.symlink(source.resolve(), destination)
            return
        except OSError:
            pass
    write_fvecs(destination, vectors)


def read_fvecs(path, count=None):
    """Reads an .fvecs file into a float32 array (optionally only the first count vectors)."""
    first_field = np.fromfile(path, dtype=np.int32, count=1)
    dimension = int(first_field[0])
    values_to_read = -1  # read all rows
    if count is not None:
        values_to_read = count * (dimension + 1)
    rows = np.fromfile(path, dtype=np.float32, count=values_to_read).reshape(-1, dimension + 1)
    return rows[:, 1:]


def _open(url, **headers):
    """Opens url with a custom User-Agent (the GloVe host rejects Python's default) and optional
    extra HTTP headers such as Range."""
    all_headers = {"User-Agent": "benchmark-download", **headers}
    request = urllib.request.Request(url, headers=all_headers)
    return urllib.request.urlopen(request)


def _save(url, path):
    """Downloads url to path."""
    with _open(url) as response, open(path, "wb") as file:
        shutil.copyfileobj(response, file)


def _bvecs_stream(url, count):
    """Streams the first count uint8 vectors from a gzipped .bvecs URL and casts them to float32
    (avoids downloading the full 92 GB BIGANN archive)."""
    with _open(url) as response, gzip.GzipFile(fileobj=response) as stream:
        dimension = struct.unpack("i", stream.read(BVECS_DIMENSION_BYTES))[0]
        rows = [np.frombuffer(stream.read(dimension), dtype=np.uint8)]
        for _ in range(count - 1):
            stream.read(BVECS_DIMENSION_BYTES)  # per-row dimension header
            rows.append(np.frombuffer(stream.read(dimension), dtype=np.uint8))
    return np.stack(rows).astype(np.float32)


def _fbin_head(url, count):
    """Fetches the first count float32 vectors from a remote .fbin file via HTTP Range requests."""
    with _open(url, Range=f"bytes=0-{FBIN_HEADER_BYTES - 1}") as response:
        available, dimension = struct.unpack("ii", response.read(FBIN_HEADER_BYTES))
    if count > available:
        raise ValueError(f"{url} holds {available} vectors, fewer than the {count} asked for")
    last_byte = FBIN_HEADER_BYTES + count * dimension * FBIN_VALUE_BYTES - 1
    with _open(url, Range=f"bytes={FBIN_HEADER_BYTES}-{last_byte}") as response:
        return np.frombuffer(response.read(), dtype=np.float32).reshape(count, dimension)


def unit_rows(vectors):
    """Normalizes each row to unit L2 norm so squared L2 ranking matches cosine similarity."""
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def _write_tiny(out_dir, vector_count):
    """Generates a synthetic standard-normal dataset in out_dir for smoke runs."""
    rng = np.random.default_rng(TINY_SEED)
    base = rng.standard_normal((vector_count, TINY_DIMENSION)).astype(np.float32)
    queries = rng.standard_normal((TINY_QUERIES, TINY_DIMENSION)).astype(np.float32)
    write_fvecs(out_dir / "queries.fvecs", queries)
    write_fvecs(out_dir / "base.fvecs", base)


def _write_gist(out_dir, vector_count, archive_url):
    """Downloads and unpacks the GIST archive, writing base.fvecs (first vector_count rows) and
    queries.fvecs (all 1,000 queries)."""
    archive = out_dir / "gist.tar.gz"
    _save(archive_url, archive)
    with tarfile.open(archive) as tar:
        tar.extractall(out_dir, filter="data")
    # GIST provides 1,000 queries and all of them are used.
    write_fvecs(out_dir / "queries.fvecs", read_fvecs(out_dir / "gist/gist_query.fvecs"))
    write_fvecs(out_dir / "base.fvecs", read_fvecs(out_dir / "gist/gist_base.fvecs", vector_count))


def _write_glove(out_dir, vector_count, file_url):
    """Downloads the GloVe HDF5 file and writes unit-normalized base.fvecs and queries.fvecs."""
    import h5py  # imported lazily because only GloVe requires h5py

    hdf5_file = out_dir / "glove-200-angular.hdf5"
    _save(file_url, hdf5_file)
    with h5py.File(hdf5_file, "r") as file:
        queries = np.asarray(file["test"][:PUBLIC_QUERIES], dtype=np.float32)
        write_fvecs(out_dir / "queries.fvecs", unit_rows(queries))
        base = np.asarray(file["train"][:vector_count], dtype=np.float32)
        write_fvecs(out_dir / "base.fvecs", unit_rows(base))


def download(name, vector_count, out_dir):
    """Prepares out_dir/base.fvecs (first vector_count rows) and out_dir/queries.fvecs for a
    dataset (tiny, bigann, deep, gist, or glove)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if name == "tiny":
        _write_tiny(out_dir, vector_count)
        return
    base_url, query_url = SOURCES[name]
    if name == "bigann":
        write_fvecs(out_dir / "queries.fvecs", _bvecs_stream(query_url, PUBLIC_QUERIES))
        write_fvecs(out_dir / "base.fvecs", _bvecs_stream(base_url, vector_count))
    elif name == "deep":
        write_fvecs(out_dir / "queries.fvecs", _fbin_head(query_url, PUBLIC_QUERIES))
        write_fvecs(out_dir / "base.fvecs", _fbin_head(base_url, vector_count))
    elif name == "gist":
        _write_gist(out_dir, vector_count, base_url)
    elif name == "glove":
        _write_glove(out_dir, vector_count, base_url)


def cut_from_larger(larger_dir, vector_count, out_dir):
    """Slices the first vector_count base vectors and copies queries.fvecs from a larger prepared
    dataset into out_dir (valid for prefix datasets BIGANN and DEEP)."""
    larger_dir = Path(larger_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base = read_fvecs(larger_dir / "base.fvecs", vector_count)
    if len(base) != vector_count:
        raise ValueError(
            f"{larger_dir / 'base.fvecs'} holds {len(base)} vectors, fewer than the"
            f" {vector_count} asked for"
        )
    # Write queries first because run.py treats base.fvecs as the completion marker.
    shutil.copyfile(larger_dir / "queries.fvecs", out_dir / "queries.fvecs")
    write_fvecs(out_dir / "base.fvecs", base)


def batch_ends(vector_count, versions):
    """Returns the exclusive end index of each equal-sized insertion batch (one per version)."""
    return [vector_count * (batch + 1) // versions for batch in range(versions)]


def skewed_versions(query_count, versions):
    """Assigns a 0-based target version to each query via Zipf's law (weight 1 / (age + 1), with
    age 0 for the most recent version), using largest-remainder rounding and a fixed shuffle."""
    ages = np.arange(versions, dtype=np.float64)
    weight = 1 / (ages + 1)
    share = weight / weight.sum() * query_count
    counts = np.floor(share).astype(np.int64)
    left_over = query_count - counts.sum()
    # Sort by largest fractional remainder (counts - share is negative remainder), breaking ties
    # toward smaller age (more recent version).
    by_remainder = np.lexsort((ages, counts - share))
    counts[by_remainder[:left_over]] += 1
    age_of_query = np.repeat(np.arange(versions, dtype=np.int64), counts)
    np.random.default_rng(SKEWED_SEED).shuffle(age_of_query)
    return [int(versions - 1 - age) for age in age_of_query]


def query_versions(query_set, query_count, versions):
    """Returns (query_rows, target_versions) in execution order for most-recent, uniform, skewed,
    or every-version workloads."""
    every_query = list(range(query_count))
    if query_set == "most-recent":
        return every_query, [versions - 1] * query_count
    if query_set == "every-version":
        rows = []
        targets = []
        for version in range(versions):
            rows.extend(every_query)
            targets.extend([version] * query_count)
        return rows, targets
    if query_set == "uniform":
        return every_query, [query % versions for query in every_query]
    if query_set != "skewed":
        raise ValueError(query_set)
    return every_query, skewed_versions(query_count, versions)


def ground_truth(base, queries, rows, targets, visible):
    """Computes the exact float64 squared L2 distance to the K-th nearest visible vector for each
    request. visible(version) returns a boolean mask of vectors visible at that version."""
    kth_distance = np.empty(len(rows))
    for version in sorted(set(targets)):
        requests = [request for request, target in enumerate(targets) if target == version]
        visible_ids = np.flatnonzero(visible(version))
        vectors = base[visible_ids].astype(np.float64)
        vector_squares = (vectors * vectors).sum(1)  # squared L2 norm of each visible vector
        # Size each query block to keep the distance matrix near 2 GB.
        queries_per_block = DISTANCE_BLOCK_VALUES // max(len(visible_ids), 1)
        queries_per_block = min(MAX_QUERIES_PER_BLOCK, queries_per_block)
        queries_per_block = max(MIN_QUERIES_PER_BLOCK, queries_per_block)
        for start in range(0, len(requests), queries_per_block):
            block = requests[start : start + queries_per_block]
            block_rows = [rows[request] for request in block]
            block_queries = queries[block_rows].astype(np.float64)
            # Fast candidate filtering via |x - q|^2 = |x|^2 - 2 q.x + |q|^2.
            query_squares = (block_queries * block_queries).sum(1)
            fast_distances = (
                vector_squares[None, :] - 2 * block_queries @ vectors.T + query_squares[:, None]
            )
            # Keep the smallest candidate_count distances per query, clamping when few are visible.
            candidate_count = K + EXTRA_CANDIDATES
            partition_at = min(candidate_count, fast_distances.shape[1] - 1)
            nearest_first = np.argpartition(fast_distances, partition_at, axis=1)
            candidates = nearest_first[:, :candidate_count]
            for position, request in enumerate(block):
                candidate_vectors = vectors[candidates[position]]
                # Re-rank candidates with explicit squared differences to avoid cancellation error.
                exact = ((candidate_vectors - block_queries[position]) ** 2).sum(1)
                kth_distance[request] = np.sort(exact)[K - 1]
    return kth_distance


def batch_operations(vector_count, versions, delete_percent_per_batch):
    """Builds ops.tsv lines plus per-vector (born, dead) version arrays for equal insertion batches
    with optional random per-batch deletions starting at version 1."""
    born = np.zeros(vector_count, dtype=np.int64)
    dead = np.full(vector_count, NEVER_DELETED, dtype=np.int64)
    operations = []
    rng = np.random.default_rng(DELETION_SEED + (delete_percent_per_batch or 0))
    start = 0
    for version, end in enumerate(batch_ends(vector_count, versions)):
        born[start:end] = version
        operations += [f"{version} a {label}" for label in range(start, end)]
        if delete_percent_per_batch and version > 0:
            # Sample deletions from vectors visible at the previous version.
            live = np.flatnonzero(dead[:start] > version)
            delete_count = round(len(live) * delete_percent_per_batch / 100)
            gone = rng.choice(live, delete_count, replace=False)
            dead[gone] = version
            operations += [f"{version} d {label}" for label in sorted(gone.tolist())]
        start = end
    return operations, born, dead


def two_version_operations(vector_count, delete_percent):
    """Builds ops.tsv lines plus (born, dead) arrays for the two-version deletion workload: version
    0 inserts all vectors and version 1 deletes delete_percent of them at random."""
    born = np.zeros(vector_count, dtype=np.int64)
    dead = np.full(vector_count, NEVER_DELETED, dtype=np.int64)
    operations = [f"0 a {label}" for label in range(vector_count)]
    rng = np.random.default_rng(DELETION_SEED + delete_percent)
    gone = rng.choice(vector_count, vector_count * delete_percent // 100, replace=False)
    dead[gone] = 1
    operations += [f"1 d {label}" for label in sorted(gone.tolist())]
    return operations, born, dead


def workload(
    data_dir,
    out_dir,
    vector_count,
    versions,
    query_set="most-recent",
    delete_percent=None,
    max_queries=None,
    delete_percent_per_batch=None,
):
    """Generates a workload folder for bench.cpp (base.fvecs, queries.fvecs, ops.tsv, requests.tsv,
    gt.tsv) and returns out_dir. Skips work if out_dir/gt.tsv already exists."""
    out_dir = Path(out_dir)
    if (out_dir / "gt.tsv").exists():
        return out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    base_source = Path(data_dir) / "base.fvecs"
    queries_source = Path(data_dir) / "queries.fvecs"
    base = read_fvecs(base_source, vector_count)
    query_vectors = read_fvecs(queries_source)
    if max_queries:
        query_vectors = query_vectors[:max_queries]
    assert len(base) == vector_count, (len(base), vector_count)

    if delete_percent is None:
        operations, born, dead = batch_operations(vector_count, versions, delete_percent_per_batch)
    else:
        assert versions == 2, "delete_percent requires a two-version workload"
        operations, born, dead = two_version_operations(vector_count, delete_percent)

    def visible(version):
        """Returns a boolean mask of vectors visible at version."""
        return (born <= version) & (dead > version)

    rows, targets = query_versions(query_set, len(query_vectors), versions)
    kth_distance = ground_truth(base, query_vectors, rows, targets, visible)
    _link_or_write_fvecs(base_source, out_dir / "base.fvecs", base)
    _link_or_write_fvecs(queries_source, out_dir / "queries.fvecs", query_vectors)
    (out_dir / "ops.tsv").write_text("\n".join(operations) + "\n", encoding="utf-8")
    request_lines = [f"{row} {target}\n" for row, target in zip(rows, targets)]
    (out_dir / "requests.tsv").write_text("".join(request_lines), encoding="utf-8")
    # Convert to Python float so repr() writes full precision without numpy scalar wrappers.
    distance_lines = [f"{distance!r}\n" for distance in kth_distance.tolist()]
    (out_dir / "gt.tsv").write_text("".join(distance_lines), encoding="utf-8")
    return out_dir


if __name__ == "__main__":
    # python3 prepare.py download <dataset> <n> <folder>
    if len(sys.argv) == 5 and sys.argv[1] == "download":
        download(sys.argv[2], int(sys.argv[3]), sys.argv[4])
    else:
        print(__doc__)
