# 1.1 regression check: 1.0.2 against 1.1 on SIFT1M and MS MARCO

**Verdict: no regression.** At every `ef` the recall is the same (within 0.003). Search QPS and latencies are within ±3.5%, and ingest within the run-to-run noise.

- **Machine:** GCP c4-standard-16 (`muninn-build2`, europe-west4), Intel Xeon Platinum 8581C, 64 GB, Linux 6.1. AVX-512 kernels were selected at run time.
- **Isolation:** no other jobs ran on the VM during the session (2026-11-29, 12:16 to 12:30 UTC). Every step was pinned to the physical cores 0-3 (`taskset -c 0-3`); their SMT siblings and the other cores stayed idle. "4 threads" is all of them.
- **Trees, built the same way** (`cargo build --release --locked -p muninn-bench`, `RUSTFLAGS=-C target-cpu=native`, rustc 1.91.0):
  - **1.0.2:** `origin/main` at de77ee5 (the 1.0.2 release plus CI and fuzz-harness changes; no engine change).
  - **1.1:** branch `muninn-1-1` at 9ceb402.
- **Order:** the trees ran alternately, step by step (`run.sh`).
- **Protocol:** the one in `docs/BENCHMARKS.md`: best of 3 runs; k = 10; M 16, ef_construction 200; 10,000 SIFT queries; 6,980 MS MARCO dev queries over the first 1,000,000 passages. Engine runs use batches of 1,000 and durability `each`.
- **Datasets:** prepared by `scripts/prepare_datasets.py`, with SHA-256 checksums verified.

Reproduce: `BASE=<1.0.2 tree> NEW=<1.1 tree> run.sh OUT`, then `python3 compare.py OUT`. The JSON files of every run are in `1.0.2/` and `1.1/`.

### SIFT1M, HNSW index alone (`hnsw`, M 16, ef_construction 200)

| | 1.0.2 | 1.1 | change |
|---|---|---|---|
| build | 43.15 s | 43.92 s | +1.8% |
| best QPS at recall@10 >= 0.95, 1 thread(s) | 16,301 | 16,381 | +0.5% |
| best QPS at recall@10 >= 0.95, 4 thread(s) | 64,455 | 62,168 | -3.5% |
| best QPS at recall@10 >= 0.99, 1 thread(s) | 7,199 | 7,150 | -0.7% |
| best QPS at recall@10 >= 0.99, 4 thread(s) | 28,084 | 28,071 | -0.0% |

| ef | recall 1.0.2 | recall 1.1 | QPS 1t 1.0.2 | QPS 1t 1.1 | QPS 4t 1.0.2 | QPS 4t 1.1 | p99 us 1.0.2 | p99 us 1.1 |
|---|---|---|---|---|---|---|---|---|
| 10 | 0.7254 | 0.7228 | 49,769 | 49,342 | 193,471 | 195,456 | 33.2 | 33.2 |
| 16 | 0.8163 | 0.8149 | 36,816 | 36,788 | 146,449 | 145,542 | 42.2 | 42.7 |
| 24 | 0.8800 | 0.8784 | 27,768 | 27,691 | 106,305 | 106,254 | 53.9 | 54.0 |
| 32 | 0.9157 | 0.9151 | 22,305 | 22,537 | 87,918 | 88,001 | 64.3 | 63.8 |
| 48 | 0.9526 | 0.9522 | 16,301 | 16,381 | 64,455 | 62,168 | 84.0 | 83.3 |
| 64 | 0.9706 | 0.9708 | 12,826 | 12,838 | 50,334 | 49,978 | 104.8 | 105.2 |
| 96 | 0.9861 | 0.9857 | 9,154 | 9,112 | 35,782 | 34,635 | 147.1 | 146.2 |
| 128 | 0.9919 | 0.9919 | 7,199 | 7,150 | 28,084 | 28,071 | 185.1 | 188.3 |
| 192 | 0.9962 | 0.9963 | 5,036 | 5,026 | 19,485 | 19,294 | 269.2 | 270.5 |
| 256 | 0.9978 | 0.9979 | 3,938 | 3,902 | 14,807 | 14,793 | 345.0 | 346.9 |
| 384 | 0.9989 | 0.9989 | 2,752 | 2,743 | 10,582 | 10,320 | 498.5 | 500.0 |
| 512 | 0.9992 | 0.9993 | 2,114 | 2,126 | 8,175 | 8,293 | 656.5 | 652.6 |

### SIFT1M through the engine (`engine-vector`: upsert in batches of 1000, durability each, flush, compact, search)

| | 1.0.2 | 1.1 | change |
|---|---|---|---|
| upsert | 41.57 s | 41.54 s | -0.1% |
| flush | 14.27 s | 13.76 s | -3.6% |
| compact | 5.73 s | 5.80 s | +1.3% |
| build total | 61.57 s | 61.10 s | -0.8% |
| best QPS at recall@10 >= 0.95, 1 thread(s) | 16,034 | 15,771 | -1.6% |
| best QPS at recall@10 >= 0.95, 4 thread(s) | 60,834 | 60,330 | -0.8% |
| best QPS at recall@10 >= 0.99, 1 thread(s) | 7,020 | 6,986 | -0.5% |
| best QPS at recall@10 >= 0.99, 4 thread(s) | 26,535 | 27,154 | +2.3% |

| ef | recall 1.0.2 | recall 1.1 | QPS 1t 1.0.2 | QPS 1t 1.1 | QPS 4t 1.0.2 | QPS 4t 1.1 | p99 us 1.0.2 | p99 us 1.1 |
|---|---|---|---|---|---|---|---|---|
| 10 | 0.7234 | 0.7225 | 45,979 | 46,223 | 182,814 | 179,833 | 34.9 | 35.3 |
| 16 | 0.8149 | 0.8151 | 34,966 | 34,939 | 136,331 | 138,692 | 44.5 | 44.3 |
| 24 | 0.8792 | 0.8791 | 26,639 | 26,620 | 103,132 | 102,745 | 55.7 | 55.3 |
| 32 | 0.9143 | 0.9144 | 21,863 | 21,621 | 85,629 | 81,925 | 65.0 | 65.9 |
| 48 | 0.9516 | 0.9527 | 16,034 | 15,771 | 60,834 | 60,330 | 84.4 | 86.7 |
| 64 | 0.9693 | 0.9700 | 12,632 | 12,532 | 48,472 | 48,036 | 106.0 | 107.0 |
| 96 | 0.9852 | 0.9854 | 8,860 | 8,896 | 34,092 | 34,054 | 150.7 | 149.4 |
| 128 | 0.9915 | 0.9918 | 7,020 | 6,986 | 26,535 | 27,154 | 189.3 | 189.8 |
| 192 | 0.9962 | 0.9961 | 4,897 | 4,834 | 18,799 | 19,071 | 273.1 | 279.2 |
| 256 | 0.9979 | 0.9977 | 3,810 | 3,763 | 14,531 | 14,729 | 353.4 | 358.3 |
| 384 | 0.9989 | 0.9989 | 2,628 | 2,639 | 10,169 | 10,250 | 518.1 | 516.4 |
| 512 | 0.9992 | 0.9992 | 2,050 | 2,049 | 7,921 | 7,531 | 666.7 | 668.6 |

### MS MARCO, 1M passages, BM25 top 10 through the engine (`engine-text`, analyzer default, 6,980 queries)

| | 1.0.2 | 1.1 | change |
|---|---|---|---|
| upsert (s) | 10.20 | 11.32 | +10.9% |
| flush (s) | 1.93 | 1.94 | +0.4% |
| compact (s) | 3.32 | 3.34 | +0.8% |
| QPS, 1 thread | 2,209.29 | 2,181.95 | -1.2% |
| QPS, 4 threads | 8,527.10 | 8,325.09 | -2.4% |
| latency p50 (us) | 334.65 | 338.37 | +1.1% |
| latency p99 (us) | 2,011.29 | 2,065.74 | +2.7% |
| top-10 overlap with the component index (1.0.2) | mean 1.0, identical sets 1.0 | | |
| top-10 overlap with the component index (1.1) | mean 1.0, identical sets 1.0 | | |

The text ingest `upsert` row (+10.9%) comes from a single run. Two more alternating runs per tree (`text-repeats/`, started with 1.1) show it is noise:

| run | upsert (s) | flush (s) | compact (s) | QPS 1t | QPS 4t | p99 (us) |
|---|---|---|---|---|---|---|
| 1.1, repeat 1 | 10.19 | 1.90 | 3.33 | 2,191 | 8,363 | 2,025 |
| 1.0.2, repeat 1 | 10.17 | 1.95 | 3.35 | 2,204 | 8,360 | 2,052 |
| 1.1, repeat 2 | 10.21 | 1.91 | 3.35 | 2,206 | 8,355 | 2,064 |
| 1.0.2, repeat 2 | 10.29 | 1.97 | 3.37 | 2,213 | 8,474 | 2,017 |

Across all three runs, 1.1 upserts 1M passages in 10.19 to 11.32 s and 1.0.2 in 10.17 to 10.29 s; 1.1's two repeats fall inside 1.0.2's range.
