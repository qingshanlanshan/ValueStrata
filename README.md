# ValueStrata

ValueStrata is a key-value store with KV separation in which the separated values are kept in a *value tree*: an LSM-tree of values, sorted by key, whose compactions reclaim the space of stale values instead of a garbage collector. A cost model of point lookups, range lookups and updates chooses, for each workload, the separation threshold, the shape of the key tree and the shape of the value tree (per level, the size ratio and the number of runs). A point lookup can read a separated value by its key while the key tree is still searched (dual-path lookup). ValueStrata is built on TerarkDB 1.4.

## Contents

| Path | What it is |
|---|---|
| `engine/` | TerarkDB 1.4 with the value tree. Main changes: `db/value_tree.{h,cc}` (value tree, its compactions, dual-path lookup), `db/compaction_job.cc` and `db/compaction_picker.cc` (key-tree and value-tree compactions in a per-level size ratio and run limit), `db/version_set.cc` (value-tree runs), `table/block_based_table_reader.cc` (sequential extent reads for range lookups, own data blocks for large values), `util/file_reader_writer.cc` (asynchronous reads) |
| `bench/` | The benchmark driver, shared by all systems so that they receive identical operation streams: `bench_terark` (ValueStrata and TerarkDB), `bench_rocksdb` (RocksDB, BlobDB, BlobDB with the Memento range filter), `bench_diffkv` (DiffKV). Every value a lookup returns is checked against the version last written |
| `optimizer/valuestrata_optimizer.py` | The cost model and the optimizer: from a workload's parameters to the threshold, both trees' shapes and the matching `bench_terark` flags |
| `baselines/` | Patches for the baselines, applied to pinned upstream commits by `run.sh baselines` |
| `run.sh` | Builds everything, prints ValueStrata's configuration for a workload, and loads and runs one workload |

## Requirements

- Linux on x86-64 (tested on Ubuntu 22.04 with Linux 6.8); kernel 5.6 or newer for buffered I/O, which uses `io_uring`.
- Packages: `build-essential cmake git libgflags-dev libaio-dev python3 python3-numpy`; for `--memcap` also `libjemalloc2` and a systemd user session.
- An NVMe SSD with about 150 GB free for the default 103 GB of data. Our machine has an Intel Core i9-13900K, 128 GB of DRAM and a 2 TB WD PC SN810 SSD.

## Build

```sh
git clone --recurse-submodules <this repository> ValueStrata && cd ValueStrata
./run.sh build        # engine + bench_terark                      -> build/bin/
./run.sh baselines    # RocksDB, BlobDB, BlobDB+M, DiffKV           -> build/bin/
```

`run.sh build` initializes the five submodules the engine needs (gflags, lz4, snappy, zlib, zstd) if they are missing. `run.sh baselines` clones MooseLSM (RocksDB 8.9), the Memento filter and DiffKV at the pinned commits into `baselines/src/`, applies the patches in `baselines/` and builds them. The DiffKV patch fixes two bugs that made lookups return wrong values: its iterator skipped values in log files not yet registered by a flush, and its garbage collector could overwrite a key updated during the collection with the key's older value. The libraries are built for the local CPU (`-march=native` or `PORTABLE=OFF`). `JOBS=<n>` limits the build's parallelism.

## Choose a configuration

```sh
./run.sh config --workload J
```

prints the threshold, the shapes of both trees (size ratio `T_i`, run limit `n_i` and survival `f_i` per level), the predicted cost per operation and the `bench_terark` flags that realize the configuration. The optimizer takes a few seconds. It can also be called directly; `python3 optimizer/valuestrata_optimizer.py --help` lists its inputs (operation mix, number of keys, value-size distribution, key skew, range-lookup length, memtable size).

## Run a workload

```sh
./run.sh run --workload J --system ours      # ValueStrata with the optimizer's configuration
./run.sh run --workload J --system rocksdb   # or terark, blobdb, memento, diffkv
```

A run loads the keys in random order, waits for background work to finish, closes the store for 15 minutes (`--pause`), reopens it, and runs 100 K warm-up and 1 M measured operations from one client thread. The log goes to `logs/`; `run.sh` prints its summary lines at the end:

- `test: <n> measured ops in <s> s` gives the throughput (operations per second over the measured operations);
- `GET_VERIFY` and `SCAN_VERIFY` report the checked values; every counter of wrong values must be 0.

The store is written to `./db` (`--db DIR` to change it); a previous store there is deleted before the load. One run takes 30 to 60 minutes at the default size. Use `--keys`, `--ops` and `--pause 0` for a quick test, e.g. `./run.sh run --workload J --keys 2000000 --ops 200000 --pause 0`.

Defaults (`run.sh` passes them to every system): 25 M keys of 24 B; value sizes log-normal with median 1 KB, σ = 2.5, capped at 16 KB (mean 4.1 KB, 103 GB in all); keys drawn from a Zipf distribution with exponent 0.9; 16 keys per range lookup; direct I/O; 1 GB block cache; 64 MB memtable; Bloom filters with 10 bits per key; 64 MB files; 16 background threads. The baselines' key trees have a 256 MB level 1 and a size ratio of 10. Flags after `--` go to the benchmark and override the defaults (the last value of a flag wins).

## Reproducing the paper's experiments

Every experiment is a set of `run.sh run` invocations, one per system (`ours terark rocksdb blobdb memento diffkv`). For ValueStrata, `run.sh` asks the optimizer for the configuration of the same workload, including the workload flags given after `--`.

| Experiment | Invocation |
|---|---|
| Default mix (a third each of point lookups, range lookups and updates) | `--workload J` |
| Workload matrix | `--workload A` ... `--workload I` (table below) |
| YCSB core workloads | `--workload ycsb-a` ... `--workload ycsb-f` (scrambled Zipf 0.99) |
| Real-world workloads | `--workload udb`, `zippydb`, `up2x` (MixGraph key model and range lengths), `linkbench` |
| Value size (data kept at about 103 GB) | `--keys 98285926 -- --value_median=256 --value_cap=4096`; 512 B: `--keys 49711019 -- --value_median=512 --value_cap=8192`; 4 KB: `--keys 6277369 -- --value_median=4096 --value_cap=65536`; 16 KB: `--keys 1571062 -- --value_median=16384 --value_cap=262144` |
| Range-lookup length | `-- --scan_length=4` (also 64, 256, 1024) |
| Key skew | `-- --zipf=0.8` (also 1.0, 1.1, 1.2) |
| Block cache (ValueStrata keeps the default mix's configuration) | `-- --block_cache_mb=64` (also 256, 4096, 16384) |
| Memory cap with buffered I/O (default mix's configuration) | `--memcap 5` (also 10, 15, 20, 25) |
| Model's sensitivity | `python3 optimizer/valuestrata_optimizer.py --help`: `--threshold_step` and the constants at the top of the file (ρ, δ, r) |

| Mix | A | B | C | D | E | F | G | H | I | J |
|---|---|---|---|---|---|---|---|---|---|---|
| Point lookups | 0.01 | 0.01 | 0.98 | 0.49 | 0.49 | 0.02 | 0.2 | 0.4 | 0.4 | 0.33 |
| Range lookups | 0.98 | 0.01 | 0.01 | 0.49 | 0.02 | 0.49 | 0.4 | 0.4 | 0.2 | 0.33 |
| Updates | 0.01 | 0.98 | 0.01 | 0.02 | 0.49 | 0.49 | 0.4 | 0.2 | 0.4 | 0.34 |

Throughput depends on the SSD; the comparison between the systems is what the experiments test. Each run uses the whole machine, so run them one at a time.

## License

The engine keeps TerarkDB's licenses (`engine/LICENSE.Apache`, `engine/LICENSE.leveldb`). The baselines are fetched from their upstream repositories under their own licenses.
