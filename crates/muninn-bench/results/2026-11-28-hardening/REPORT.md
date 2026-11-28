# Hardening for 1.0: fuzzing, soak and scale (2026-11-28)

Results of issue #32. How to rerun everything: `docs/FUZZING.md` (fuzzing and soak) and `crates/muninn-bench/examples/scale.rs` (scale).

**Machine.** GCP `c4-standard-16` (Intel Xeon Platinum 8581C, 16 vCPUs, 58 GiB RAM, network persistent disk `nvme_card-pd`), Debian 12, kernel 6.1. The VM was shared with other workstreams; every run here used only 4 vCPUs (`taskset -c 2,3,10,11`), unless stated otherwise. Rust 1.91.0 (tests, scale), nightly 2026-11-21 with cargo-fuzz 0.13.2 (fuzzing).

## Fuzzing

One pass, every target on its own core (`-fork=1`, `-max_len` 64 KiB for files, 16 KiB otherwise, `-timeout=20`, `-rss_limit_mb=2048`), starting from the seed corpus (`fuzz/examples/seeds.rs`). File-format targets ran under AddressSanitizer, the whole-database and server targets without it.

| target | time | executions | corpus at end | result |
|---|---|---|---|---|
| `container` | 15 min | 36.7 M | 86 | clean |
| `flat` | 30 min | 4.24 M | 660 | 2 out-of-memory reports, both harness (see below) |
| `hnsw` | 30 min (7 min of it paused) | 0.94 M | 1687 | clean |
| `text` | 30 min (7 min paused) | 0.28 M | 959 | clean |
| `payload` | 15 min | 41.8 M | 87 | clean |
| `idmap` | 15 min | 35.2 M | 230 | clean |
| `filter_index` | 30 min | 5.72 M | 736 | clean |
| `manifest` | 15 min | 18.5 M | 1016 | clean |
| `tombstone` | 15 min | 19.1 M | 92 | clean |
| `wal` | 15 min | 1.43 M | 475 | 89 crashes, one bug (#2 below), fixed |
| `engine_files` | 30 min (7 min paused) | 70 k | 1472 | duplicate-id reports from damaged id maps: harness too strict, relaxed |
| `engine_wal` | 30 min | 226 k | 1388 | clean |
| `filter_json` | 15 min | 30.4 M | 2171 | clean |
| `schema_json` | 15 min | 27.8 M | 2548 | clean |
| `server` | 30 min | 1.05 M | 1742 | clean |

Every crash input was replayed after its fix (or harness correction) and no longer fails. On the final merged tree (after the 1.0 compatibility, operations, Python and release merges) all targets were rebuilt and every corpus input (about 16 000, the whole corpus each run left) was replayed: no failure. "Paused": the fuzzers were stopped (SIGSTOP) for 7 minutes while `scripts/check.sh` ran.

**Not done, and why.** These runs used the parser code of `main` 9cb6dcf plus the fixes below. The 1.0 compatibility work merged afterwards (refusing data from newer versions, setting aside log files with damaged headers, unknown manifest keys) was built and smoke-run with every target, but not fuzzed for long: a longer second pass on the merged code (2 hours for the main formats) was planned and dropped when the build VM was released. The run times are shorter than the 20-30 minutes asked for some targets (15 min for the small, fast formats, which reached tens of millions of executions with coverage flat for most of the run). Rerun with `scripts/fuzz.sh -t 3600 <target>`; the CI workflow `.github/workflows/fuzz.yml` runs every target for 2 minutes per pull request and 30 minutes nightly.

## Bugs found and fixed

Every fix has a regression test that runs in `cargo test` and was seen to fail before the fix.

| # | found by | problem | fix | regression test |
|---|---|---|---|---|
| 1 | review request from the operations workstream, confirmed by a test | A write-ahead log damaged at a point below the manifest's checkpoint was accepted silently, losing the acknowledged writes recorded after the damage in the same log file. `Core::open` meant to refuse such a log but compared against `Recovery::last_lsn`, which recovery raises to the checkpoint, so the check could never fire. | `Recovery::end_lsn` (where the records found end, never raised by a skip ahead); `Core::open` compares that. | `muninn-db` `tests/hardening.rs::log_damaged_below_the_checkpoint_refuses_to_open` (failed with "damaged log accepted; acknowledged writes lost: true"); `muninn-store` `tests/wal.rs::end_lsn_is_where_the_records_end_even_after_a_skip_ahead` |
| 2 | `wal` fuzz target (89 crash inputs, all this case) | A log file whose name puts its first LSN inside the previous file's records (a stray or misnamed file) was treated as the next file; with a header not matching its name it was re-initialised as an empty file starting there, so recovery reported a log end below records it had replayed and the next append reused their LSNs. | Recovery cuts after the previous file and sets the offending file and later ones aside, so the collection refuses to open and reports the damage. | `muninn-store` `tests/wal.rs::file_starting_inside_the_previous_one_is_set_aside` (failed with "log end 4 below record 10") |

Fuzzing found no panic, hang, out-of-memory or AddressSanitizer report in any parser of the 1.0 code. The other crash reports during the runs were harness mistakes, fixed in the harness: duplicate result ids from deliberately damaged id maps (allowed for damaged files; still checked for valid data), allocations sized by an absurd vector dimension that a file with no vectors may claim (the engine checks segment dimensions against the schema), an assertion about records below the replay start, and timeouts while the fuzzers were paused.

## Soak

`MUNINN_SOAK_SECS=3600 MUNINN_SOAK_KEYS=1000 cargo test -p muninn-db --release --test soak -- --ignored soak_long`, seed 1795877114348160187, on one core (3 writers, 3 readers and a maintenance thread sharing it, which makes for many interleavings), code of 9cb6dcf plus the first fix:

| | |
|---|---|
| duration | 3600 s, 1400 cycles |
| cycle ends | 670 clean closes, 430 crashes at failpoints (112 after a segment write, 112 after a manifest commit, 108 after a compaction write, 98 after a compaction commit), 300 kills of a writing child process |
| writes | 8.25 M documents upserted and 1.31 M deleted in-process, plus the batches of the killed children |
| reads checked | 4.58 M searches (vector, text, hybrid, with payload filters and id filters), 1.15 M gets |
| result | **clean**: no wrong, missing, duplicate, out-of-order or stale result, no lost acknowledged write, no half-applied batch after any reopen |
| HNSW recall (unchanged documents strictly better than the last hit) | 1.0000 |

The short version (`soak_short`, 8 s, about 12 cycles) runs in every `cargo test` and passed on the final merged tree. During development the soak test found no engine bug; the only failure it ever reported was a bookkeeping mistake in the test itself (versions in flight in a killed child), fixed before the long run.

## Scale: 10 million vectors

`crates/muninn-bench/examples/scale.rs`, raw results in `scale/`. Synthetic clustered data: 10 000 000 vectors of 128 dimensions (1000 Gaussian centres, spread 0.35 around each), generated from the document id; L2 metric; HNSW `m = 16`, `ef_construction = 200`, no quantisation; every document has a filterable integer `c = id % 10`. Exact neighbours for 200 queries come from a brute-force pass over all 10 M vectors (29 s on 4 cores). Code: 9cb6dcf plus the hardening fixes, default `Options` except durability "sync every 10 ms". 4 vCPUs.

### Ingest

| | |
|---|---|
| upserts (batches of 1000, through the write-ahead log) | 1246 s, **8 025 documents/s** |
| flush | 35 s |
| ingest until every segment had its graph | **1321 s (22.0 min)** |
| segments | 3.35 M, 3.35 M, 3.15 M, 0.15 M documents, all HNSW (background merges stop at `max_merge_docs` = 4 M) |
| disk | **7.44 GB** (raw vectors 5.12 GB) |
| peak RSS during ingest | **5.6 GB** (0.65 GB after) |
| `compact()` into one segment | 1315 s (21.9 min), peak RSS **17.2 GB** (including mapped file pages), disk 7.31 GB after |

### Search, everything in memory

"1 client": one query at a time (each search itself uses the 4 cores across segments); "4 clients": 4 concurrent queries, over queries not searched before. Latencies are one client's. Recall@10 against exact search.

| layout | ef | recall@10 | QPS 1 client | QPS 4 clients | p50 ms | p99 ms |
|---|---|---|---|---|---|---|
| 4 segments | 32 | 0.697 | 7 233 | 10 009 | 0.13 | 0.21 |
| 4 segments | 64 | 0.861 | 4 616 | 6 381 | 0.20 | 0.33 |
| 4 segments | 128 | 0.947 | 2 954 | 4 041 | 0.31 | 0.54 |
| 4 segments | 256 | 0.980 | 2 041 | 2 601 | 0.46 | 0.79 |
| 1 segment (compacted) | 32 | 0.529 | 13 052 | 25 405 | 0.08 | 0.14 |
| 1 segment | 64 | 0.731 | 7 665 | 16 588 | 0.13 | 0.23 |
| 1 segment | 128 | 0.876 | 4 272 | 9 824 | 0.22 | 0.39 |
| 1 segment | 256 | 0.945 | 2 531 | 6 038 | 0.38 | 0.67 |

With a payload filter matching 10% of the documents (`c = 3`):

| layout | ef | recall@10 | QPS 1 client | QPS 4 clients | p50 ms | p99 ms |
|---|---|---|---|---|---|---|
| 4 segments | 32 | 0.986 | 457 | 903 | 2.14 | 2.65 |
| 4 segments | 128 | 0.997 | 362 | 627 | 2.70 | 3.51 |
| 1 segment | 32 | 0.932 | 573 | 1 244 | 1.74 | 2.22 |
| 1 segment | 128 | 0.973 | 399 | 932 | 2.48 | 3.06 |

### Search, collection larger than memory

The 4-segment collection (7.44 GB) reopened in a cgroup with `MemoryMax` 4 GiB and 2 GiB (`systemd-run --scope -p MemoryMax=... -p MemorySwapMax=0`), its files evicted from the page cache first, 400 warm-up queries, then the same measurements (each stopped after 60 s, so fewer queries at high ef).

| memory | ef | recall@10 | QPS 1 client | QPS 4 clients | p50 ms | p99 ms |
|---|---|---|---|---|---|---|
| 4 GiB | 32 | 0.697 | 6.0 | 4.1 | 130 | 506 |
| 4 GiB | 64 | 0.861 | 3.6 | 2.8 | 269 | 621 |
| 4 GiB | 128 | 0.958 | 2.2 | 1.7 | 391 | 1 116 |
| 2 GiB | 32 | 0.708 | 1.8 | 1.9 | 557 | 817 |
| 2 GiB | 64 | 0.868 | 1.2 | 1.1 | 841 | 1 229 |
| 2 GiB | 128 | 0.961 | 0.7 | 0.8 | 1 327 | 1 652 |
| 2 GiB, filter 10% | 32 | 0.989 | 0.46 | 0.51 | 2 214 | 3 313 |

The process read 22.9 GB (4 GiB run) and 26.3 GB (2 GiB run) from disk. During the runs the disk served about 3 700 reads/s of 4 KiB each: no read amplification (vectors are mapped with random-access advice), searches simply wait for the disk's IOPS limit, and more clients do not help. Opening the collection took 6.7 s under 2 GiB (cold). Recall is unchanged: results stay correct, only slow.

### What this shows

- **Correct at 10 M.** Ingest, background merges, flush, compaction and reopen worked at 10 M documents with no error; recall is lower than in the published SIFT1M benchmarks at the same `ef` because this synthetic data (Gaussian clusters in 128 dimensions) is harder, not because of scale: it rises steadily with `ef`, and filtered searches reach 0.99.
- **Memory for merges.** Background merging held up to 5.6 GB at `max_merge_docs` = 4 M (about 2.2 times the vectors of the largest merge), and `compact()` into a single 10 M segment needed 17.2 GB resident (about 2 times the collection's vectors, plus mapped pages). A full compaction therefore needs RAM in proportion to the whole collection; on machines with less RAM, lower `max_merge_docs` and avoid `compact()`. Not changed in this release.
- **One big graph is not better.** The compacted single segment is twice as fast at the same `ef` but needs a larger `ef` for the same recall; at about 0.945 recall the 4-segment layout (ef 128: 2 954 QPS) and the single segment (ef 256: 2 531 QPS) are close.
- **Larger than memory without quantisation is disk-bound**: about 1000 times slower than in memory on this network disk. Not measured: the same with SQ8 codes (1.3 GB for 10 M vectors, small enough to stay in memory while only the re-ranked candidates are read from disk). The SQ8 build was scheduled after the compaction and dropped when the VM was released.
- **Filtered search** (10% of documents) is 8-16 times slower than unfiltered search, with higher recall.

Not measured: SQ8 at 10 M (in memory and larger than memory), the 1-segment layout under a memory limit, ingest under a memory limit, collections larger than 10 M.
