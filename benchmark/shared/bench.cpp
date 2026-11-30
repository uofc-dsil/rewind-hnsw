// One benchmark driver for every system in the paper's evaluation.
// Built three ways: with -DBENCH_REWINDHNSW against this repository's hnswlib/ (Rewind-HNSW), with
// -DBENCH_HNSWLIB against upstream hnswlib (naive versioning, single-version HNSW), and with
// -DBENCH_TANNS against TANNS, which sits on upstream hnswlib (TANNS, compressed TANNS).
// CMakeLists.txt gives each build its compiler flags.
//
// Reads a workload folder written by prepare.py:
//   base.fvecs      the vectors, label = row number
//   ops.tsv         one operation per line: <version> <a|d> <label>, versions in increasing order
//   queries.fvecs   the query vectors
//   requests.tsv    one query per line, in run order: <query row> <target version>
//   gt.tsv          one line per request: the exact squared distance of its 10th nearest visible
//                   vector
// Prints a table with one row per search width and target version group ("all", and each version
// with --by-version):
//   system ef target recall mean_us requests build_s index_bytes threads
// With --history (Rewind-HNSW only) it runs no query and prints one row on what the retained history
// holds:
//   system lists deltas deltas_per_list neighbors_per_delta list_length bytes_vs_copies
// With --save-ids DIR it also writes DIR/<system>-ef<width>.txt after the queries of each width:
// one line per request, the labels it returned in the order returned. DIR must exist.
//
// Builds run on --threads threads (default 1). TANNS and compressed TANNS always build on one
// thread: each operation gets its own timestamp, in order, which is the only way TANNS
// takes writes.
// Queries run one at a time on the main thread, after the build, each timed alone. One untimed pass
// over the requests comes first. index_bytes is resident memory after the build minus resident
// memory after reading the input files.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

#if defined(BENCH_REWINDHNSW)
#include "hnswlib/hnswlib.h"
#elif defined(BENCH_HNSWLIB)
#include "hnswlib/hnswlib.h"
#elif defined(BENCH_TANNS)
#include "hnswlib/hnswlib.h"
#include "timestamp_graph.h"
#else
#error "build with -DBENCH_REWINDHNSW, -DBENCH_HNSWLIB or -DBENCH_TANNS"
#endif

using Clock = std::chrono::steady_clock;

// Every field of an .fvecs file takes 4 bytes: the dimension that starts a row and each value of
// the row.
static const int FVECS_FIELD_BYTES = 4;

// Exit codes. 2 is for a run the driver cannot do with what it was given: a wrong or missing
// argument, a system name that is not in this build, a .fvecs file it cannot open, a gt.tsv with
// another number of lines than requests.tsv, or a --save-ids file it cannot write. 3 is for a
// query on a version the Rewind-HNSW index no longer keeps.
static const int EXIT_BAD_INPUT = 2;
static const int EXIT_VERSION_NOT_KEPT = 3;

// A returned vector counts as a hit when its distance is no larger than that of the exact k-th
// neighbor, within this tolerance: once as a distance and once as a share of the k-th distance.
// The distance in gt.tsv and the one computed here add the same squared differences in another
// order, so their last digits can differ. With the tolerance, a vector exactly as far as the k-th
// neighbor still counts.
static const double DISTANCE_TOLERANCE = 1e-10;

// The key of the row over all requests in the table of results. The row of one version has the
// version's number as its key.
static const long ALL_VERSIONS = -1;

// Returns the resident memory of this process in bytes. It is the number of resident pages in
// /proc/self/statm times the page size, or 0 if that file cannot be read. main() reads it before
// and after the build to get index_bytes.
static size_t rss_bytes() {
    long total_pages = 0;
    long resident_pages = 0;
    FILE *statm = std::fopen("/proc/self/statm", "r");
    if (statm) {
        if (std::fscanf(statm, "%ld %ld", &total_pages, &resident_pages) != 2) {
            resident_pages = 0;
        }
        std::fclose(statm);
    }
    return (size_t)resident_pages * (size_t)sysconf(_SC_PAGESIZE);
}

// Reads an .fvecs file (each row: its dimension as a 4-byte integer, then its values as floats).
// Returns the values of all rows in one array and sets dimension and count to the dimension and
// the row count. Exits if the file cannot be opened.
static std::vector<float> read_fvecs(const std::string &path, size_t &dimension, size_t &count) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        std::fprintf(stderr, "cannot open %s\n", path.c_str());
        std::exit(EXIT_BAD_INPUT);
    }
    // Every row has the same dimension, so the first row's dimension gives the size of a row, and
    // the file size then gives the number of rows.
    int first_dimension = 0;
    file.read((char *)&first_dimension, FVECS_FIELD_BYTES);
    dimension = (size_t)first_dimension;
    file.seekg(0, std::ios::end);
    count = (size_t)file.tellg() / (FVECS_FIELD_BYTES * (dimension + 1));
    file.seekg(0);
    std::vector<float> values(count * dimension);
    for (size_t row = 0; row < count; row++) {
        file.seekg(FVECS_FIELD_BYTES, std::ios::cur); // skip the row's dimension
        file.read((char *)&values[row * dimension], FVECS_FIELD_BYTES * dimension);
    }
    return values;
}

// One line of ops.tsv: at this version, add ('a') or delete ('d') the vector with this label.
struct Op {
    size_t version;
    char kind;
    size_t label;
};

// One line of requests.tsv: the row of the query vector and the version the query is asked on.
struct Req {
    size_t query;
    size_t version;
};

// The command line. job is the workload folder (--job) and save_ids the folder of --save-ids, empty
// when no labels are saved. M and efc are the index parameters M and ef_construction, efs the
// search widths to run at, and k the number of neighbors a query asks for.
struct Args {
    std::string system;
    std::string job;
    std::string save_ids;
    size_t M = 16;
    size_t efc = 200;
    size_t seed = 100;
    size_t threads = 1;
    size_t k = 10;
    std::vector<size_t> efs;
    bool by_version = false;
    bool history = false;
};

// Reads the command line into an Args. Exits with a message on an unknown argument, on a flag
// without its value, and when --system, --job or --efs is missing.
static Args parse(int argc, char **argv) {
    Args args;
    for (int i = 1; i < argc; i++) {
        std::string flag = argv[i];
        // The value after the current flag. Exits if there is none. It is a lambda on purpose: the
        // compiler inlines parse into main, and a separate function here would change the machine
        // code of the timed loop there.
        auto next = [&]() {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", flag.c_str());
                std::exit(EXIT_BAD_INPUT);
            }
            return std::string(argv[++i]);
        };
        if (flag == "--system") {
            args.system = next();
        } else if (flag == "--job") {
            args.job = next();
        } else if (flag == "--M") {
            args.M = std::stoul(next());
        } else if (flag == "--efc") {
            args.efc = std::stoul(next());
        } else if (flag == "--seed") {
            args.seed = std::stoul(next());
        } else if (flag == "--threads") {
            args.threads = std::stoul(next());
        } else if (flag == "--k") {
            args.k = std::stoul(next());
        } else if (flag == "--by-version") {
            args.by_version = true;
        } else if (flag == "--history") {
            args.history = true;
        } else if (flag == "--save-ids") {
            args.save_ids = next();
        } else if (flag == "--efs") {
            // A comma-separated list of search widths, for example 10,20,40.
            std::stringstream list(next());
            std::string width;
            while (std::getline(list, width, ',')) {
                args.efs.push_back(std::stoul(width));
            }
        } else {
            std::fprintf(stderr, "unknown argument %s\n", flag.c_str());
            std::exit(EXIT_BAD_INPUT);
        }
    }
    if (args.system.empty() || args.job.empty() || args.efs.empty()) {
        std::fprintf(stderr, "usage: bench --system S --job DIR --efs 10,20,... [--M 16 --efc 200 "
                             "--seed 100 --threads 1 --by-version --history --save-ids DIR]\n");
        std::exit(EXIT_BAD_INPUT);
    }
    return args;
}

// Runs body(i) for every i from 0 to count - 1 on the given number of threads.
template <class Body> static void parallel_for(size_t count, size_t threads, Body body) {
    if (threads <= 1) {
        for (size_t i = 0; i < count; i++) {
            body(i);
        }
        return;
    }
    std::atomic<size_t> next_index{0};
    std::vector<std::thread> workers;
    for (size_t worker = 0; worker < threads; worker++) {
        workers.emplace_back([&]() {
            // Each worker takes the next index no worker has taken yet, until none is left. The
            // loop takes an index and tests it in one step: i = next_index++ gives this worker
            // the next index, and the loop ends once that index is past the last one. It is
            // written this way on purpose: the workers run the insertions of a build, the
            // build is timed, and another form of the loop changes their machine code.
            for (size_t i; (i = next_index++) < count;) {
                body(i);
            }
        });
    }
    for (auto &worker : workers) {
        worker.join();
    }
}

// One system: build() applies every operation, search() answers one request.
struct System {
    // Virtual, so deleting a system through a System pointer runs the destructor of its own type.
    virtual ~System() = default;
    // Builds the system from the operations of ops.tsv, taken in order. versions is the number of
    // versions in the workload.
    virtual void build(const std::vector<Op> &ops, size_t versions) = 0;
    // Sets the search width (ef) of the queries that follow.
    virtual void set_ef(size_t ef) = 0;
    // Answers one request: searches for the k nearest vectors of the query among those visible at
    // version (0-based) and returns their labels.
    virtual std::vector<size_t> search(const float *query, size_t version) = 0;
    // Prints the --history row, which describes Rewind-HNSW's reverse deltas. No other system has that
    // row, so the others print an error and exit here.
    virtual void print_history() {
        std::fprintf(stderr, "--history needs the Rewind-HNSW build\n");
        std::exit(EXIT_BAD_INPUT);
    }
};

// What every system needs from the workload and the command line. main() sets them before the
// build and nothing changes them after. They are globals on purpose: a system reads them
// directly, and passing them through each system would change the code a timed query runs.
//
// The vectors of base.fvecs, one after the other.
static const float *g_base;
// The dimension of a vector.
static size_t g_dim;
// The number of vectors in base.fvecs.
static size_t g_n;
// The number of neighbors a query asks for (--k). gt.tsv holds the distance of the 10th neighbor,
// so recall is right only at 10, the default.
static size_t g_k;
// The build threads (--threads).
static size_t g_threads;
// The index parameter M (--M).
static size_t g_M;
// The index parameter ef_construction (--efc).
static size_t g_efc;
// The random seed of the index (--seed).
static size_t g_seed;

#if defined(BENCH_REWINDHNSW)
// Rewind-HNSW: one index from this repository's hnswlib/. It answers queries on any version it keeps.
struct RewindHNSW : System {
    hnswlib::L2Space space{g_dim};
    std::unique_ptr<hnswlib::HierarchicalNSW<float>> index;
    // Applies the operations version by version, passing each one's version number to the index.
    // The number of versions is not used here: how many the index keeps is fixed at compile time
    // (HNSW_MAX_VERSIONS).
    void build(const std::vector<Op> &ops, size_t) override {
        index.reset(new hnswlib::HierarchicalNSW<float>(&space, g_n, g_M, g_efc, g_seed));
        // One version at a time: its insertions first, on the build threads, then its deletions one
        // by one. prepare.py writes the operations of a version in that order.
        for (size_t first = 0; first < ops.size();) {
            size_t end = first;
            while (end < ops.size() && ops[end].version == ops[first].version) {
                end++;
            }
            std::vector<size_t> added;
            std::vector<size_t> deleted;
            for (size_t position = first; position < end; position++) {
                // The label goes to the list of its kind: added for 'a', deleted for 'd'.
                (ops[position].kind == 'a' ? added : deleted).push_back(ops[position].label);
            }
            size_t version = ops[first].version;
            parallel_for(added.size(), g_threads, [&](size_t position) {
                // Adds the vector whose label is added[position]. The false is replace_deleted,
                // hnswlib's mode that reuses the slot of a deleted vector. It is off.
                index->addPoint(g_base + added[position] * g_dim, added[position], false, version);
            });
            for (size_t label : deleted) {
                index->markDelete(label, version);
            }
            first = end;
        }
    }
    // Sets the search width of the index.
    void set_ef(size_t ef) override {
        index->setEf(ef);
    }
    // Searches for the k nearest vectors visible at version and returns their labels, closest
    // first. Exits if the index no longer keeps that version.
    std::vector<size_t> search(const float *query, size_t version) override {
        hnswlib::QueryStatus status;
        // The nullptr is the label filter: there is none.
        auto neighbors = index->searchKnnCloserFirst(query, g_k, &status, nullptr, version);
        if (status != hnswlib::QueryStatus::Ok) {
            std::fprintf(stderr,
                         "version %zu is no longer kept: build with a larger HNSW_MAX_VERSIONS\n",
                         version);
            std::exit(EXIT_VERSION_NOT_KEPT);
        }
        std::vector<size_t> labels;
        for (auto &neighbor : neighbors) {
            labels.push_back(neighbor.second);
        }
        return labels;
    }
    // Returns part divided by whole, or 0 when whole is 0 (for example when the index holds no
    // delta).
    static double ratio(size_t part, size_t whole) {
        if (whole == 0) {
            return 0.0;
        }
        return (double)part / (double)whole;
    }
    // What the history holds after the build, from one walk over the reverse deltas of every
    // adjacency list at every level. A reverse delta restores the older state of its list.
    // neighbors_per_delta is the mean number of neighbors a delta replaces, list_length the mean
    // length of the list it restores, and bytes_vs_copies the bytes of the packed deltas divided by
    // the bytes that whole copies of those older lists would take.
    void print_history() override {
        size_t lists = 0;
        size_t deltas = 0;
        size_t replaced = 0;
        size_t length = 0;
        size_t delta_bytes = 0;
        size_t copy_bytes = 0;
        for (hnswlib::tableint node = 0; node < index->cur_element_count; node++) {
            for (int level = 0; level <= index->element_levels_[node]; level++) {
                // The base level and the upper levels keep their histories in different places.
                auto *history = level == 0 ? index->get_historical_list(node)
                                           : index->get_upper_historical_list(node, level);
                lists++;
                // history is null for a list that has kept no delta yet. The loop then does not
                // run, and the list still counts in lists.
                for (size_t i = 0; history && i < history->count; i++) {
                    // A delta is laid out as [version ID][older length][number of replacements]
                    // [the replacements]. The byte after the first two fields is that number.
                    char *delta = index->history_record(history, i);
                    size_t older_length = index->get_entry_adj_size(delta);
                    deltas++;
                    replaced += *(const uint8_t *)(delta + index->size_version_header_);
                    length += older_length;
                    delta_bytes += index->delta_slot_size(delta);
                    copy_bytes +=
                        index->size_version_header_ + older_length * sizeof(hnswlib::tableint);
                }
            }
        }
        std::printf("system lists deltas deltas_per_list neighbors_per_delta list_length "
                    "bytes_vs_copies\n");
        std::printf("rewindhnsw %zu %zu %.3f %.3f %.3f %.4f\n", lists, deltas, ratio(deltas, lists),
                    ratio(replaced, deltas), ratio(length, deltas), ratio(delta_bytes, copy_bytes));
    }
};
#endif

#if defined(BENCH_HNSWLIB)
// Naive versioning: one upstream hnswlib index per version, holding the vectors visible at that
// version. single == true keeps only the most recent version (the single-version HNSW reference).
struct Naive : System {
    bool single;
    hnswlib::L2Space space{g_dim};
    std::vector<std::unique_ptr<hnswlib::HierarchicalNSW<float>>> copies;
    // only_last_version is stored in single: true for the single-version HNSW reference, false
    // for naive versioning.
    explicit Naive(bool only_last_version) : single(only_last_version) {}
    // Builds one index per version from the vectors visible at it, replaying the operations up to
    // that version. With single, only the last version gets one and the earlier slots stay empty.
    void build(const std::vector<Op> &ops, size_t versions) override {
        std::vector<char> live(g_n, 0);
        size_t next_op = 0;
        for (size_t version = 0; version < versions; version++) {
            // After this loop, live[label] says whether the vector is visible at this version. A
            // deleted vector is left out of the index of the version that deletes it and of every
            // version after, not marked in them.
            for (; next_op < ops.size() && ops[next_op].version == version; next_op++) {
                live[ops[next_op].label] = ops[next_op].kind == 'a';
            }
            if (single && version + 1 < versions) {
                copies.emplace_back();
                continue;
            }
            std::vector<size_t> labels;
            for (size_t label = 0; label < g_n; label++) {
                if (live[label]) {
                    labels.push_back(label);
                }
            }
            // The second argument is the capacity of the index: at least 1, also when no vector
            // is visible at the version.
            auto *copy = new hnswlib::HierarchicalNSW<float>(
                &space, std::max<size_t>(labels.size(), 1), g_M, g_efc, g_seed);
            parallel_for(labels.size(), g_threads, [&](size_t position) {
                // Adds the vector whose label is labels[position].
                copy->addPoint(g_base + labels[position] * g_dim, labels[position]);
            });
            copies.emplace_back(copy);
        }
    }
    // Sets the search width of every index that was built. With single, earlier slots are empty.
    void set_ef(size_t ef) override {
        for (auto &copy : copies) {
            if (copy) {
                copy->setEf(ef);
            }
        }
    }
    // Searches the index of the request's version (with single, always the last one) for the k
    // nearest vectors and returns their labels, closest first.
    std::vector<size_t> search(const float *query, size_t version) override {
        auto &copy = copies[single ? copies.size() - 1 : version];
        auto neighbors = copy->searchKnnCloserFirst(query, g_k);
        std::vector<size_t> labels;
        for (auto &neighbor : neighbors) {
            labels.push_back(neighbor.second);
        }
        return labels;
    }
};
#endif

#if defined(BENCH_TANNS)
// TANNS and compressed TANNS through the TANNS index class, one timestamp per operation in
// operation order. A query on version v uses the timestamp of the last operation of batch v.
template <class Index> struct Tanns : System {
    hnswlib::L2Space space{g_dim};
    std::unique_ptr<Index> index;
    // The timestamp of the last operation of each version. A query on a version runs at it.
    std::vector<timestampgraph::timestamp_t> version_ts;
    // The search width. main() sets it with set_ef before any search. 10 is the default of
    // TANNS's searchKnn.
    size_t ef = 10;
    // Applies the operations in order, each at its own timestamp, and keeps in version_ts the
    // timestamp of each version's last operation. A version with no operation takes the timestamp
    // of the version before it. The first version has none before it and would keep -1.
    void build(const std::vector<Op> &ops, size_t versions) override {
        // The fourth argument is the node size, M / 2 as in the TANNS example.
        index.reset(new Index(&space, g_n, g_M, g_M / 2, g_efc, g_seed));
        // -1 marks a version that has had no operation so far.
        version_ts.assign(versions, -1);
        timestampgraph::timestamp_t timestamp = 0;
        for (const Op &op : ops) {
            if (op.kind == 'a') {
                index->addPoint(g_base + op.label * g_dim, op.label, timestamp);
            } else {
                index->markDelete(op.label, timestamp);
            }
            // Stores this operation's timestamp as the last one of its version so far, then
            // moves to the next timestamp. It is one statement on purpose: the build is timed,
            // and split in two it compiles to other machine code.
            version_ts[op.version] = timestamp++;
        }
        // Nothing changes at a version with no operation, so a query on it sees what the version
        // before it sees.
        for (size_t version = 1; version < versions; version++) {
            if (version_ts[version] < 0) {
                version_ts[version] = version_ts[version - 1];
            }
        }
    }
    // Keeps the search width for search(): TANNS's search takes it with each query.
    void set_ef(size_t width) override {
        ef = width;
    }
    // Searches at the timestamp of the request's version and returns the labels farthest first, the
    // order TANNS's result queue hands them out.
    std::vector<size_t> search(const float *query, size_t version) override {
        auto neighbors = index->searchKnn(query, g_k, version_ts[version], ef);
        std::vector<size_t> labels;
        while (!neighbors.empty()) {
            labels.push_back(neighbors.top().second);
            neighbors.pop();
        }
        return labels;
    }
};
// The index types of TANNS and compressed TANNS, with the template arguments of TANNS's
// TimestampGraph and CompressedTimestampGraph classes.
using TannsIndex =
    timestampgraph::TimestampGraphBase<float, size_t,
                                       timestampgraph::NeighborsMgrWithPossibleNeighbors<size_t>>;
using CTannsIndex =
    timestampgraph::TimestampGraphBase<float, hnswlib::tableint,
                                       timestampgraph::NeighborTreeMgrWithPossibleNeighbors>;
#endif

// Reads the workload and builds the index of the chosen system, timing the build and measuring its
// memory. Then runs the requests at each search width and prints one row per width and target
// version group. With --history it prints the history row after the build and runs no query.
// It is one function on purpose: the timed loop is in it, and the compiler lays that loop out
// together with the rest of the function, so moving a step out changes the loop's machine code.
// The steps are numbered instead.
int main(int argc, char **argv) {
    // Step 1. Read the command line and the two vector files.
    Args args = parse(argc, argv);
    size_t query_dim;
    size_t query_count;
    std::vector<float> base = read_fvecs(args.job + "/base.fvecs", g_dim, g_n);
    std::vector<float> queries = read_fvecs(args.job + "/queries.fvecs", query_dim, query_count);
    g_base = base.data();
    g_k = args.k;
    g_threads = args.threads;
    g_M = args.M;
    g_efc = args.efc;
    g_seed = args.seed;

    // Step 2. Read the operations, the requests and the ground truth. The number of versions is one
    // more than the largest version an operation or a request names.
    std::vector<Op> ops;
    size_t versions = 0;
    {
        std::ifstream file(args.job + "/ops.tsv");
        Op op;
        while (file >> op.version >> op.kind >> op.label) {
            ops.push_back(op);
            versions = std::max(versions, op.version + 1);
        }
    }
    std::vector<Req> requests;
    {
        std::ifstream file(args.job + "/requests.tsv");
        Req request;
        while (file >> request.query >> request.version) {
            requests.push_back(request);
            versions = std::max(versions, request.version + 1);
        }
    }
    // The exact squared distance of each request's k-th nearest visible vector.
    std::vector<double> kth_distance;
    {
        std::ifstream file(args.job + "/gt.tsv");
        double distance;
        while (file >> distance) {
            kth_distance.push_back(distance);
        }
    }
    if (kth_distance.size() != requests.size()) {
        std::fprintf(stderr, "gt.tsv has %zu lines for %zu requests\n", kth_distance.size(),
                     requests.size());
        return EXIT_BAD_INPUT;
    }
    // For each label, the first version at which it is visible and the first at which it no longer
    // is. NEVER stands for a label that is not inserted, or not deleted.
    const size_t NEVER = (size_t)-1;
    std::vector<size_t> born(g_n, NEVER);
    std::vector<size_t> dead(g_n, NEVER);
    for (const Op &op : ops) {
        // An insertion sets born of its label, a deletion sets dead.
        (op.kind == 'a' ? born : dead)[op.label] = op.version;
    }

    // Step 3. Make the system named on the command line. Each build of the driver holds only its
    // own systems.
    std::unique_ptr<System> chosen;
#if defined(BENCH_REWINDHNSW)
    if (args.system == "rewindhnsw") {
        chosen.reset(new RewindHNSW());
    }
#elif defined(BENCH_HNSWLIB)
    if (args.system == "naive") {
        chosen.reset(new Naive(false));
    } else if (args.system == "hnsw") {
        chosen.reset(new Naive(true));
    }
#else
    if (args.system == "tanns") {
        chosen.reset(new Tanns<TannsIndex>());
    } else if (args.system == "ctanns") {
        chosen.reset(new Tanns<CTannsIndex>());
    }
    g_threads = 1; // TANNS always builds on one thread, so the threads column says 1
#endif
    if (!chosen) {
        std::fprintf(stderr, "system %s is not in this build\n", args.system.c_str());
        return EXIT_BAD_INPUT;
    }

    // Step 4. Build the index. The build is timed, and the resident memory is read before and after
    // it: index_bytes is what the build added on top of the input files already in memory.
    size_t memory_before_build = rss_bytes();
    auto build_start = Clock::now();
    chosen->build(ops, versions);
    double build_s = std::chrono::duration<double>(Clock::now() - build_start).count();
    size_t index_bytes = rss_bytes() - memory_before_build;
    if (args.history) {
        chosen->print_history();
        // As at the end of main: the process ends here, so the index is not torn down.
        chosen.release();
        return 0;
    }

    // Step 5. Print the column names, then run every request once without timing it, at the first
    // search width. The timed passes come after this warm-up.
    std::printf("system ef target recall mean_us requests build_s index_bytes threads\n");
    std::fflush(stdout);
    std::vector<std::vector<size_t>> answers(requests.size());
    std::vector<double> micros(requests.size());
    chosen->set_ef(args.efs[0]);
    for (const Req &request : requests) {
        chosen->search(&queries[request.query * query_dim], request.version);
    }

    // Steps 6 to 9 run once for each search width.
    for (size_t ef : args.efs) {
        // Step 6. The timed pass at this search width: one request at a time, on this thread. Only
        // the search and the storing of its answer in answers[i] are between the two clock reads.
        chosen->set_ef(ef);
        for (size_t i = 0; i < requests.size(); i++) {
            const float *query = &queries[requests[i].query * query_dim];
            auto start = Clock::now();
            answers[i] = chosen->search(query, requests[i].version);
            micros[i] = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
        }

        // Step 7. With --save-ids, write the labels each request returned, one line per request.
        if (!args.save_ids.empty()) {
            std::string path =
                args.save_ids + "/" + args.system + "-ef" + std::to_string(ef) + ".txt";
            std::ofstream out(path);
            for (const auto &labels : answers) {
                for (size_t label : labels) {
                    out << label << ' ';
                }
                out << '\n';
            }
            if (!out.flush()) {
                std::fprintf(stderr, "cannot write %s\n", path.c_str());
                return EXIT_BAD_INPUT;
            }
        }

        // Step 8. Score the answers. recall@k: a returned label is a hit if it is visible at the
        // target version and no farther than the exact k-th neighbor. A label returned twice counts
        // once. Hits and microseconds are added up per row of the table: one row over all requests
        // and, with --by-version, one row per target version.
        std::map<long, std::pair<double, double>> hits_and_micros;
        std::map<long, size_t> request_count;
        for (size_t i = 0; i < requests.size(); i++) {
            const float *query = &queries[requests[i].query * query_dim];
            size_t version = requests[i].version;
            size_t hits = 0;
            std::vector<size_t> seen;
            for (size_t label : answers[i]) {
                // Skip a label that is not visible at the target version: out of range, never
                // inserted, inserted later, or deleted by then.
                if (label >= g_n || born[label] == NEVER || born[label] > version ||
                    (dead[label] != NEVER && dead[label] <= version)) {
                    continue;
                }
                if (std::find(seen.begin(), seen.end(), label) != seen.end()) {
                    continue;
                }
                seen.push_back(label);
                double distance = 0;
                for (size_t j = 0; j < g_dim; j++) {
                    double difference = (double)g_base[label * g_dim + j] - query[j];
                    distance += difference * difference;
                }
                if (distance <=
                    kth_distance[i] + DISTANCE_TOLERANCE + DISTANCE_TOLERANCE * kth_distance[i]) {
                    hits++;
                }
            }
            // The request counts in the row over all requests and, with --by-version, in the row
            // of its own version.
            for (long row_key : {ALL_VERSIONS, (long)version}) {
                if (row_key != ALL_VERSIONS && !args.by_version) {
                    continue;
                }
                hits_and_micros[row_key].first += hits;
                hits_and_micros[row_key].second += micros[i];
                request_count[row_key]++;
            }
        }

        // Step 9. Print the rows. row.first is the key of a row (negative only for ALL_VERSIONS),
        // row.second.first its hits and row.second.second its microseconds. recall is the hits over
        // k times the requests of the row, and mean_us the microseconds over the requests. A
        // version is printed as its number plus 1, because the table counts versions from 1.
        for (auto &row : hits_and_micros) {
            size_t row_requests = request_count[row.first];
            std::printf("%s %zu %s %.5f %.2f %zu %.3f %zu %zu\n", args.system.c_str(), ef,
                        row.first < 0 ? "all" : std::to_string(row.first + 1).c_str(),
                        row.second.first / (double)(g_k * row_requests),
                        row.second.second / row_requests, row_requests, build_s, index_bytes,
                        g_threads);
        }
        std::fflush(stdout);
    }
    // The process ends here, so the index is not torn down: no system's destructor is part of a
    // run.
    chosen.release();
    return 0;
}
