# HNSW build scaling (muninn-perf-build, #28)

**Dedicated GCP c4-standard-16, nothing else running. All engines measured in one session (2026-11-28, 14:49 to 16:35 UTC), one run after another, on the same machine.**

- Machine: c4-standard-16 (europe-west4-a), INTEL(R) XEON(R) PLATINUM 8581C CPU @ 2.30GHz, 8 cores / 16 hardware threads, 63 GB RAM, Linux 6.1.0-56-cloud-amd64, muninn SIMD level avx512.
- muninn: "after" = c8cc0ebd6c1eddcedd3dde53f5adbba99c2c4519 (branch `muninn-perf-build`), "before" = ac3828c8c74ad6b01aa6b0285779c6df2fd0e952 (main at the start of the work, the commit of the issue's numbers). Both built with rustc 1.91.0, `RUSTFLAGS=-C target-cpu=native`, `cargo build --release --locked -p muninn-bench`. hnswlib 0.8.0 (built from source with `-march=native`), faiss-cpu 1.16.0.
- M = 16, ef_construction = 200, k = 10, all 10,000 queries, full `ef` sweep. 16 threads = `taskset -c 0-15`; 4 threads = `taskset -c 0,1,8,9` (two physical cores, as in the earlier 4-thread runs). Three builds per engine and dataset at 16 threads, two at 4 threads, interleaved (each round runs every engine once). Build time is the wall time until the index is searchable (muninn: `HnswIndex::build`, cosine normalisation included; faiss gets pre-normalised vectors, see `docs/BENCHMARKS.md`).
- Commands (`session.sh` here, `session-log.txt` its progress log), per build:
  - `taskset -c $CPUS muninn-bench hnsw --data ~/datasets/$DS --ef 10,16,24,32,48,64,96,128,192,256,384,512 --threads $T --runs 1`
  - `taskset -c $CPUS python -I scripts/run_ann.py --engine {hnswlib,faiss} --data ~/datasets/$DS --ef ... --threads $T --runs 1`
- JSON: `<dataset>__<engine>__M16_efc200__[after-c8cc0eb__|before-ac3828c__]t<threads>__rep<n>.json`; `system.json` is the machine description.

## Result

Fastest build of the three engines on all three datasets, at 16 and at 4 threads. At 16 threads (best of three): SIFT-1M 17.6 s (hnswlib 27.5, faiss 28.0), GloVe-100 29.8 s (faiss 35.0, hnswlib 37.8), NYTimes-256 9.8 s (hnswlib 12.0, faiss 12.7). Against the code before this work: 19% faster on SIFT, 29% on GloVe, 40% on NYTimes at 16 threads, and 7%, 16%, 33% at 4 threads. Speed-up from 4 to 16 threads is now 3.7 to 3.8 (before: 3.2 to 3.4; hnswlib 3.6 to 3.7, faiss 3.3 to 3.7).

## What limited scaling

Phase times of the build before the change (ac3828c with timing added, one build each, same VM):

| phase | NYTimes 4 thr | NYTimes 16 thr | GloVe 4 thr | GloVe 16 thr | SIFT 16 thr |
|---|---|---|---|---|---|
| store + normalise (serial) | 0.12 | 0.12 | 0.21 | 0.22 | 0.17 |
| fit and encode SQ8 build codes (serial encode) | 0.39 | 0.41 | 0.56 | 0.55 | 0.61 |
| parallel inserts | 51.09 | 13.66 | 121.97 | 32.61 | 16.66 |
| anchoring (protected spanning tree, serial) | 1.83 | 2.12 | 6.00 | 10.26 | 3.83 |
| renumbering for locality (serial) | 0.12 | 0.13 | 0.50 | 0.50 | 0.39 |
| total | 53.5 | 16.4 | 129.2 | 44.1 | 21.7 |

1. **Anchoring was serial and grew with the thread count.** After the parallel inserts, every node got a protected parent one node at a time, in id order: its nearest out-neighbour already in the tree took it into its list (adding an edge and evicting another for about 40% of nodes on GloVe-100), and for 2% of the nodes that needed a full beam search. On GloVe-100 that was 10.3 s of 44 s at 16 threads (6.0 s at 4 threads; more nodes need the search after a more concurrent build).
2. **Back-link re-prunes dominated the inserts.** `perf` at 16 threads on NYTimes-256: 47% of all samples in full-precision distance kernels, 34% of the total in the neighbour-selection heuristic of `connect` (re-pruning a full list when a back-link arrives). Every re-prune recomputed the pairwise distances among the node's current neighbours, although most of them had passed the same checks in the previous re-prune.
3. Smaller serial parts: encoding the SQ8 build codes and normalising cosine vectors (0.5 to 0.8 s together).
4. Not limiting: lock contention (no locking function among the profile's leading symbols; the node locks are striped over 65,536 mutexes), rayon granularity of the insert loop (tasks of at most 256 inserts changed nothing), memory bandwidth (insert time scaled 3.7 times from 2 to 8 cores, like hnswlib's whole build).

## What changed

- **Re-prunes skip checks whose outcome is known** (ac06eca). Each node records how many leading entries of its level-0 list are an output of the heuristic (each kept against all before it). A check between two such entries depends on the vectors only and is known to pass, so it is skipped; only checks involving newly appended entries are computed. The lists are identical: a one-thread build with the shortcut equals the reference byte for byte. NYTimes-256 inserts at 16 threads: 13.6 s to 9.3 s; GloVe-100: 32.6 to 27.8 s.
- **Parallel anchoring with the same parents** (c8cc0eb). Every pending node is taken in parallel by its nearest older neighbour (smaller id, or the root): the nearest older node in its own list, else the nearest older node an SQ8-coded search finds, which becomes its protected parent (set under that node's lock). In id order the nodes already in the tree are exactly the older ones, so these are the parents the serial pass picked. Parents are older, so no cycle can form. A serial pass in id order admits each node whose parent is in the tree and anchors the few that no older node could take with the old serial steps, reusing the candidates already ranked (2.7 thousand of 1 million nodes on SIFT, 4.4 thousand on GloVe-100). Anchoring now takes 0.5 s on SIFT and 1.0 s on GloVe-100 at 16 threads. The parallel loop uses tasks of at most 64 nodes: the nodes needing a search cost about 1000 times more than the rest, and with rayon's default splitting the loop ran on about three threads.
- **SQ8 encoding and cosine normalisation in parallel** (ac06eca), identical output (block-parallel encoding is tested against row-by-row encoding).

A first version (ac06eca) anchored by a breadth-first walk of the graph (each node under the edge it is first reached by), which changed no list. In a full session on this VM it cost recall at high `ef`: over three builds each at 16 threads, recall@10 at ef 512 fell from 0.9334 to 0.9319 on GloVe-100 and from 0.9403 to 0.9392 on NYTimes-256, with non-overlapping ranges. The serial anchoring's edge from each node's nearest older neighbour, protected against later eviction, helps recall; adding it as an unprotected edge recovered only part of the loss. c8cc0eb keeps exactly that edge, and that session's results were discarded.

## After the session: 0ee77df

Testing the merged branch turned up one more correctness bug in c8cc0eb's anchoring: a debug assertion failed once in three `MUNINN_ISA=scalar` test runs. A node without a parent with a low id could find every tree node's list full of protected edges to children not yet admitted (details in the commit). 0ee77df fixes it by admitting complete parent chains first. That changes only the parents of the roughly 0.4% of nodes that no older node could take. Two builds per dataset of 0ee77df (merged with main 467016b) at 16 threads, same VM, after the session (`final-0ee77df/`): SIFT-1M 17.5 and 17.5 s, GloVe-100 29.7 and 29.6 s, NYTimes-256 9.8 and 9.9 s. Recall@10 at ef 64/256/384/512: SIFT 0.9706/0.9978/0.9990/0.9993 and 0.9696/0.9978/0.9989/0.9992, GloVe 0.7782/0.8953/0.9188/0.9333 and 0.7800/0.8952/0.9186/0.9332, NYTimes 0.8555/0.9169/0.9309/0.9408 and 0.8532/0.9173/0.9315/0.9407. These are the same as c8cc0eb in the session, within noise.

## Recall

Recall@10 at equal `ef` is unchanged within build-to-build noise. Averaged over the 12 `ef` values, "after" minus "before" is +0.0000 (SIFT), -0.0007 (GloVe) and -0.0003 (NYTimes) at 16 threads, and +0.0001, -0.0005 and -0.0001 at 4 threads. The largest single differences are -0.0020 (GloVe, 4 threads, ef 24) and +0.0024 (NYTimes, 16 threads, ef 24).

How large the noise is: the same "before" binary, built three times in each of two sessions on this VM (the discarded first session and this one), differs between sessions by -0.0010 on GloVe averaged over `ef` (-0.0025 at worst) and by up to +0.0022 on NYTimes (the first session's "before" runs are in `first-session/`). With two or three builds, `ef` points whose ranges do not overlap occur in both directions for every dataset (for example SIFT ef 10 at 16 threads, +0.0015). muninn's recall stays above hnswlib's and faiss's at every `ef` on every dataset.

## Tables

### Build seconds, 16 threads

Best of the builds in bold, every build in brackets.

| dataset | muninn after (c8cc0eb) | muninn before (ac3828c) | hnswlib 0.8.0 | faiss-hnsw 1.16.0 |
|---|---|---|---|---|
| sift-128-euclidean | **17.6** (17.6, 17.7, 17.7) | **21.7** (21.8, 22.3, 21.7) | **27.5** (27.6, 27.5, 27.6) | **28.0** (28.1, 28.0, 28.1) |
| glove-100-angular | **29.8** (29.9, 29.8, 29.9) | **41.7** (41.9, 41.7, 45.2) | **37.8** (37.8, 37.9, 37.9) | **35.0** (35.1, 35.1, 35.0) |
| nytimes-256-angular | **9.8** (9.8, 9.8, 9.8) | **16.3** (16.3, 16.4, 16.5) | **12.0** (12.0, 12.0, 12.0) | **12.7** (12.8, 12.7, 12.7) |

### Build seconds, 4 threads

Best of the builds in bold, every build in brackets.

| dataset | muninn after (c8cc0eb) | muninn before (ac3828c) | hnswlib 0.8.0 | faiss-hnsw 1.16.0 |
|---|---|---|---|---|
| sift-128-euclidean | **65.0** (65.0, 68.7) | **69.9** (69.9, 72.9) | **100.7** (100.7, 103.6) | **101.2** (101.2, 103.0) |
| glove-100-angular | **113.5** (113.5, 115.6) | **135.0** (135.0, 137.0) | **140.2** (140.2, 140.8) | **129.4** (130.1, 129.4) |
| nytimes-256-angular | **37.5** (37.6, 37.5) | **56.1** (56.1, 56.2) | **43.4** (43.7, 43.4) | **42.4** (42.4, 43.8) |

### Recall@10 at equal ef, 16 threads

Mean over the builds, [min-max]. All 10,000 queries.


#### sift-128-euclidean

| ef | muninn after (c8cc0eb) | muninn before (ac3828c) | hnswlib 0.8.0 | faiss-hnsw 1.16.0 |
|---|---|---|---|---|
| 10 | 0.7252 [0.7249-0.7255] | 0.7237 [0.7231-0.7248] | 0.7080 [0.7067-0.7093] | 0.7157 [0.7157-0.7157] |
| 16 | 0.8154 [0.8138-0.8165] | 0.8147 [0.8147-0.8148] | 0.8007 [0.7998-0.8013] | 0.8075 [0.8075-0.8075] |
| 24 | 0.8791 [0.8784-0.8801] | 0.8800 [0.8794-0.8803] | 0.8660 [0.8655-0.8666] | 0.8735 [0.8735-0.8735] |
| 32 | 0.9149 [0.9141-0.9164] | 0.9150 [0.9147-0.9155] | 0.9035 [0.9032-0.9038] | 0.9108 [0.9108-0.9108] |
| 48 | 0.9520 [0.9517-0.9524] | 0.9524 [0.9521-0.9526] | 0.9434 [0.9431-0.9437] | 0.9485 [0.9485-0.9485] |
| 64 | 0.9696 [0.9694-0.9699] | 0.9703 [0.9699-0.9708] | 0.9634 [0.9633-0.9635] | 0.9675 [0.9675-0.9675] |
| 96 | 0.9855 [0.9853-0.9859] | 0.9856 [0.9853-0.9859] | 0.9816 [0.9815-0.9817] | 0.9835 [0.9835-0.9835] |
| 128 | 0.9916 [0.9915-0.9917] | 0.9917 [0.9914-0.9919] | 0.9894 [0.9893-0.9894] | 0.9904 [0.9904-0.9904] |
| 192 | 0.9962 [0.9961-0.9963] | 0.9962 [0.9961-0.9963] | 0.9953 [0.9952-0.9953] | 0.9955 [0.9955-0.9955] |
| 256 | 0.9979 [0.9977-0.9980] | 0.9978 [0.9977-0.9979] | 0.9973 [0.9972-0.9973] | 0.9974 [0.9974-0.9974] |
| 384 | 0.9989 [0.9989-0.9990] | 0.9989 [0.9989-0.9989] | 0.9986 [0.9986-0.9987] | 0.9987 [0.9987-0.9987] |
| 512 | 0.9992 [0.9992-0.9992] | 0.9992 [0.9991-0.9992] | 0.9990 [0.9989-0.9990] | 0.9990 [0.9990-0.9990] |

#### glove-100-angular

| ef | muninn after (c8cc0eb) | muninn before (ac3828c) | hnswlib 0.8.0 | faiss-hnsw 1.16.0 |
|---|---|---|---|---|
| 10 | 0.4885 [0.4875-0.4902] | 0.4892 [0.4871-0.4925] | 0.4718 [0.4688-0.4747] | 0.4758 [0.4758-0.4758] |
| 16 | 0.5762 [0.5747-0.5791] | 0.5777 [0.5756-0.5796] | 0.5568 [0.5540-0.5598] | 0.5629 [0.5629-0.5629] |
| 24 | 0.6457 [0.6446-0.6464] | 0.6462 [0.6455-0.6473] | 0.6252 [0.6228-0.6277] | 0.6313 [0.6313-0.6313] |
| 32 | 0.6891 [0.6883-0.6896] | 0.6901 [0.6891-0.6908] | 0.6697 [0.6690-0.6707] | 0.6755 [0.6755-0.6755] |
| 48 | 0.7446 [0.7437-0.7455] | 0.7454 [0.7445-0.7462] | 0.7276 [0.7272-0.7278] | 0.7315 [0.7315-0.7315] |
| 64 | 0.7783 [0.7771-0.7792] | 0.7787 [0.7779-0.7792] | 0.7624 [0.7621-0.7628] | 0.7639 [0.7639-0.7639] |
| 96 | 0.8191 [0.8187-0.8198] | 0.8208 [0.8201-0.8212] | 0.8060 [0.8055-0.8064] | 0.8064 [0.8064-0.8064] |
| 128 | 0.8448 [0.8444-0.8456] | 0.8455 [0.8447-0.8462] | 0.8319 [0.8313-0.8324] | 0.8322 [0.8322-0.8322] |
| 192 | 0.8759 [0.8753-0.8770] | 0.8758 [0.8752-0.8762] | 0.8635 [0.8628-0.8639] | 0.8628 [0.8628-0.8628] |
| 256 | 0.8948 [0.8944-0.8954] | 0.8950 [0.8945-0.8956] | 0.8839 [0.8838-0.8842] | 0.8827 [0.8827-0.8827] |
| 384 | 0.9184 [0.9179-0.9187] | 0.9187 [0.9181-0.9190] | 0.9094 [0.9094-0.9095] | 0.9067 [0.9067-0.9067] |
| 512 | 0.9329 [0.9324-0.9332] | 0.9333 [0.9329-0.9337] | 0.9254 [0.9249-0.9257] | 0.9212 [0.9212-0.9212] |

#### nytimes-256-angular

| ef | muninn after (c8cc0eb) | muninn before (ac3828c) | hnswlib 0.8.0 | faiss-hnsw 1.16.0 |
|---|---|---|---|---|
| 10 | 0.6300 [0.6287-0.6324] | 0.6288 [0.6274-0.6301] | 0.5894 [0.5869-0.5915] | 0.6081 [0.6081-0.6081] |
| 16 | 0.7138 [0.7120-0.7151] | 0.7128 [0.7113-0.7152] | 0.6783 [0.6758-0.6814] | 0.6922 [0.6922-0.6922] |
| 24 | 0.7706 [0.7679-0.7740] | 0.7682 [0.7665-0.7697] | 0.7388 [0.7371-0.7397] | 0.7523 [0.7523-0.7523] |
| 32 | 0.8003 [0.7985-0.8027] | 0.8009 [0.7996-0.8021] | 0.7756 [0.7742-0.7769] | 0.7840 [0.7840-0.7840] |
| 48 | 0.8360 [0.8337-0.8386] | 0.8362 [0.8359-0.8367] | 0.8170 [0.8162-0.8179] | 0.8216 [0.8216-0.8216] |
| 64 | 0.8554 [0.8534-0.8569] | 0.8557 [0.8551-0.8567] | 0.8385 [0.8378-0.8395] | 0.8428 [0.8428-0.8428] |
| 96 | 0.8774 [0.8767-0.8781] | 0.8778 [0.8771-0.8783] | 0.8644 [0.8640-0.8646] | 0.8665 [0.8665-0.8665] |
| 128 | 0.8900 [0.8885-0.8922] | 0.8908 [0.8896-0.8918] | 0.8792 [0.8791-0.8793] | 0.8809 [0.8809-0.8809] |
| 192 | 0.9054 [0.9044-0.9069] | 0.9070 [0.9060-0.9082] | 0.8954 [0.8953-0.8955] | 0.8980 [0.8980-0.8980] |
| 256 | 0.9162 [0.9156-0.9173] | 0.9174 [0.9167-0.9184] | 0.9062 [0.9058-0.9068] | 0.9085 [0.9085-0.9085] |
| 384 | 0.9302 [0.9292-0.9313] | 0.9317 [0.9312-0.9325] | 0.9211 [0.9201-0.9218] | 0.9233 [0.9233-0.9233] |
| 512 | 0.9397 [0.9391-0.9405] | 0.9409 [0.9403-0.9413] | 0.9314 [0.9311-0.9315] | 0.9327 [0.9327-0.9327] |

### Recall@10 at equal ef, 4 threads

Mean over the builds, [min-max]. All 10,000 queries.


#### sift-128-euclidean

| ef | muninn after (c8cc0eb) | muninn before (ac3828c) | hnswlib 0.8.0 | faiss-hnsw 1.16.0 |
|---|---|---|---|---|
| 10 | 0.7235 [0.7223-0.7247] | 0.7237 [0.7237-0.7237] | 0.7097 [0.7082-0.7111] | 0.7157 [0.7157-0.7157] |
| 16 | 0.8151 [0.8149-0.8153] | 0.8150 [0.8149-0.8151] | 0.8019 [0.8007-0.8030] | 0.8075 [0.8075-0.8075] |
| 24 | 0.8790 [0.8787-0.8792] | 0.8789 [0.8789-0.8790] | 0.8654 [0.8651-0.8658] | 0.8735 [0.8735-0.8735] |
| 32 | 0.9159 [0.9155-0.9163] | 0.9145 [0.9144-0.9146] | 0.9036 [0.9030-0.9041] | 0.9108 [0.9108-0.9108] |
| 48 | 0.9523 [0.9523-0.9524] | 0.9522 [0.9520-0.9525] | 0.9435 [0.9435-0.9435] | 0.9485 [0.9485-0.9485] |
| 64 | 0.9706 [0.9704-0.9708] | 0.9702 [0.9698-0.9706] | 0.9635 [0.9635-0.9635] | 0.9675 [0.9675-0.9675] |
| 96 | 0.9857 [0.9856-0.9858] | 0.9856 [0.9855-0.9858] | 0.9818 [0.9817-0.9818] | 0.9835 [0.9835-0.9835] |
| 128 | 0.9919 [0.9918-0.9919] | 0.9918 [0.9917-0.9919] | 0.9893 [0.9892-0.9894] | 0.9904 [0.9904-0.9904] |
| 192 | 0.9963 [0.9962-0.9963] | 0.9964 [0.9964-0.9964] | 0.9953 [0.9952-0.9954] | 0.9955 [0.9955-0.9955] |
| 256 | 0.9979 [0.9979-0.9979] | 0.9980 [0.9979-0.9980] | 0.9973 [0.9973-0.9973] | 0.9974 [0.9974-0.9974] |
| 384 | 0.9989 [0.9989-0.9989] | 0.9990 [0.9990-0.9990] | 0.9985 [0.9985-0.9985] | 0.9987 [0.9987-0.9987] |
| 512 | 0.9992 [0.9992-0.9993] | 0.9993 [0.9993-0.9993] | 0.9989 [0.9989-0.9990] | 0.9990 [0.9990-0.9990] |

#### glove-100-angular

| ef | muninn after (c8cc0eb) | muninn before (ac3828c) | hnswlib 0.8.0 | faiss-hnsw 1.16.0 |
|---|---|---|---|---|
| 10 | 0.4894 [0.4891-0.4896] | 0.4892 [0.4889-0.4895] | 0.4665 [0.4656-0.4673] | 0.4758 [0.4758-0.4758] |
| 16 | 0.5775 [0.5775-0.5776] | 0.5780 [0.5770-0.5790] | 0.5529 [0.5520-0.5539] | 0.5629 [0.5629-0.5629] |
| 24 | 0.6469 [0.6468-0.6470] | 0.6489 [0.6485-0.6493] | 0.6229 [0.6221-0.6237] | 0.6313 [0.6313-0.6313] |
| 32 | 0.6917 [0.6917-0.6917] | 0.6933 [0.6931-0.6936] | 0.6685 [0.6676-0.6694] | 0.6755 [0.6755-0.6755] |
| 48 | 0.7458 [0.7453-0.7464] | 0.7460 [0.7459-0.7462] | 0.7252 [0.7248-0.7256] | 0.7315 [0.7315-0.7315] |
| 64 | 0.7794 [0.7790-0.7797] | 0.7793 [0.7787-0.7800] | 0.7605 [0.7602-0.7608] | 0.7639 [0.7639-0.7639] |
| 96 | 0.8213 [0.8212-0.8214] | 0.8208 [0.8205-0.8210] | 0.8048 [0.8047-0.8048] | 0.8064 [0.8064-0.8064] |
| 128 | 0.8459 [0.8455-0.8463] | 0.8462 [0.8459-0.8465] | 0.8314 [0.8311-0.8316] | 0.8322 [0.8322-0.8322] |
| 192 | 0.8762 [0.8760-0.8765] | 0.8767 [0.8767-0.8767] | 0.8630 [0.8629-0.8631] | 0.8628 [0.8628-0.8628] |
| 256 | 0.8948 [0.8942-0.8955] | 0.8953 [0.8953-0.8953] | 0.8838 [0.8837-0.8839] | 0.8827 [0.8827-0.8827] |
| 384 | 0.9185 [0.9183-0.9188] | 0.9188 [0.9184-0.9193] | 0.9093 [0.9092-0.9093] | 0.9067 [0.9067-0.9067] |
| 512 | 0.9336 [0.9331-0.9341] | 0.9339 [0.9333-0.9345] | 0.9252 [0.9252-0.9252] | 0.9212 [0.9212-0.9212] |

#### nytimes-256-angular

| ef | muninn after (c8cc0eb) | muninn before (ac3828c) | hnswlib 0.8.0 | faiss-hnsw 1.16.0 |
|---|---|---|---|---|
| 10 | 0.6308 [0.6279-0.6337] | 0.6311 [0.6294-0.6328] | 0.5879 [0.5841-0.5916] | 0.6081 [0.6081-0.6081] |
| 16 | 0.7140 [0.7120-0.7159] | 0.7138 [0.7135-0.7141] | 0.6762 [0.6756-0.6768] | 0.6922 [0.6922-0.6922] |
| 24 | 0.7697 [0.7695-0.7700] | 0.7698 [0.7694-0.7701] | 0.7399 [0.7365-0.7434] | 0.7523 [0.7523-0.7523] |
| 32 | 0.8010 [0.8000-0.8020] | 0.8010 [0.8010-0.8010] | 0.7773 [0.7752-0.7794] | 0.7840 [0.7840-0.7840] |
| 48 | 0.8379 [0.8371-0.8388] | 0.8379 [0.8376-0.8383] | 0.8157 [0.8134-0.8180] | 0.8216 [0.8216-0.8216] |
| 64 | 0.8566 [0.8561-0.8570] | 0.8575 [0.8570-0.8580] | 0.8379 [0.8364-0.8396] | 0.8428 [0.8428-0.8428] |
| 96 | 0.8778 [0.8768-0.8788] | 0.8773 [0.8772-0.8774] | 0.8633 [0.8629-0.8637] | 0.8665 [0.8665-0.8665] |
| 128 | 0.8904 [0.8901-0.8908] | 0.8905 [0.8904-0.8905] | 0.8787 [0.8784-0.8790] | 0.8809 [0.8809-0.8809] |
| 192 | 0.9061 [0.9057-0.9064] | 0.9061 [0.9054-0.9068] | 0.8953 [0.8947-0.8960] | 0.8980 [0.8980-0.8980] |
| 256 | 0.9167 [0.9166-0.9168] | 0.9171 [0.9169-0.9173] | 0.9061 [0.9057-0.9065] | 0.9085 [0.9085-0.9085] |
| 384 | 0.9308 [0.9307-0.9308] | 0.9308 [0.9304-0.9313] | 0.9207 [0.9205-0.9208] | 0.9233 [0.9233-0.9233] |
| 512 | 0.9399 [0.9396-0.9401] | 0.9402 [0.9402-0.9403] | 0.9308 [0.9308-0.9308] | 0.9327 [0.9327-0.9327] |
