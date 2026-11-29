# First searches after a cold start: without and with preload (#48)

**Result.** Opened cold, a 1-million-vector collection answered its first searches in about 500 ms each (median 15 ms, p99 550 ms over the first 1,000) and needed about a minute for those 1,000 searches, reading 650 MB from disk one 4 KiB page at a time. With `Options::preload`, opening took 2.7 s longer and every search from the first one on was as fast as in a warm process: median 0.075 ms, p99 0.15 ms. `Options::lock_memory` behaves the same and locks all 737 MB. Recall is identical in every mode (same index): 0.975 at `ef` 64.

- **Machine:** GCP c4-standard-16 (`muninn-build2`, europe-west4), Intel Xeon Platinum 8581C, 64 GB, Linux 6.1, boot disk Hyperdisk Balanced 120 GB (385 MB/s measured with `dd iflag=direct bs=8M`). `RLIMIT_MEMLOCK` 7.4 GiB.
- **Isolation:** the VM is shared: other workspaces built and tested on the other cores during the runs (load average 3 to 7). Every step was pinned to cores 4, 5, 12, 13 (`taskset`), `RAYON_NUM_THREADS=4`. The disk is shared too, so cold numbers vary between runs (see the three runs per mode).
- **Tree:** branch `muninn-memory` at 1230e6b plus the read-ahead change in this commit (`madvise(MADV_WILLNEED)` in 128 KiB pieces), built with `cargo build --release --locked -p muninn-bench --example scale` and `RUSTFLAGS=-C target-cpu=native`, rustc 1.91.0.
- **Data:** `scale build --n 1000000 --dim 128 --compact` (`build.json`): clustered synthetic vectors, L2, HNSW M 16, ef_construction 200, no quantization, one segment, 737 MB of segment files (vectors and graph 666 MB).
- **Protocol** (`scale cold --queries 1000 --runs 3`, `cold.json`): per run and mode, every file of the database is dropped from the page cache (`posix_fadvise(POSIX_FADV_DONTNEED)`), the database is opened (`none`: default options; `preload`; `lock`: `lock_memory`), then 1,000 fresh queries (k 10, ef 64) run one after another on one thread, each timed, and then the same 1,000 again (warm). The modes alternate. Disk reads are from `/proc/self/io`.

Reproduce on Linux:

```sh
cargo build --release -p muninn-bench --example scale
target/release/examples/scale build --dir DIR --n 1000000 --dim 128 --compact --out build.json
target/release/examples/scale cold --dir DIR --queries 1000 --runs 3 --out cold.json
```

## Results (median of 3 runs; all runs in `cold.json`)

| | none | preload | lock_memory |
|---|---|---|---|
| open | 0.71 s | 2.68 s | 2.63 s |
| resident after open | 8.7 MB of 737 MB | 737 MB | 737 MB (all locked) |
| disk read: open / open and 1,000 searches | 8.8 MB / 653 MB | 737 MB / 737 MB | 737 MB / 737 MB |
| first search | 486 ms | 0.11 ms | 0.11 ms |
| mean of the first 10 searches | 500 ms | 0.10 ms | 0.10 ms |
| mean of the first 100 searches | 338 ms | 0.10 ms | 0.09 ms |
| p50 of the first 1,000 searches | 15.1 ms | 0.075 ms | 0.073 ms |
| p99 of the first 1,000 searches | 553 ms | 0.15 ms | 0.15 ms |
| max | 1,406 ms | 0.22 ms | 0.20 ms |
| time for the first 1,000 searches | 64.4 s | 0.08 s | 0.08 s |
| open plus 1,000 searches | 65 s | 2.8 s | 2.7 s |
| the same 1,000 searches again (warm): p50 / p99 | 0.075 / 0.15 ms | 0.070 / 0.14 ms | 0.070 / 0.14 ms |
| recall@10 | 0.975 | 0.975 | 0.975 |
| `Collection::stats()` call (residency of 737 MB via `mincore`) | 0.62 ms | 0.31 ms | 0.31 ms |

`stats()` now asks the OS which pages are resident (`mincore`, one byte per 4 KiB page); for this collection that costs 0.3 ms with everything resident and 0.6 ms when most pages are not.

## Read-ahead in 128 KiB pieces

The first version issued one `madvise(MADV_WILLNEED)` per 8 MiB piece (`cold-one-willneed-per-8mib.json`, same protocol, tree 1230e6b). Preloading then took 43 to 49 s, 17 MB/s: Linux reads only the first read-ahead window of each `madvise` call (here 256 KiB, the larger of the device's largest request and its read-ahead size), and the vector file is advised `MADV_RANDOM`, so touching the remaining pages read them one 4 KiB page at a time. Advising 128 KiB pieces gets the whole range read asynchronously: 2.7 s, 275 MB/s, 16 times faster. The test `will_need_reads_a_whole_cold_file_ahead` (`crates/muninn-store/tests/memory.rs`) fails with the old behaviour ("only 262144 of 8388608 bytes were read ahead").
