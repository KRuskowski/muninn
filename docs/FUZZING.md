# Fuzzing, soak and scale testing

muninn promises that bad input never crashes it: a damaged file, a corrupt write-ahead log or a malformed request gives an error, never a panic, a hang or unbounded memory use. This page describes how that promise is tested.

## Fuzzing

The fuzz targets live in `fuzz/`, a separate cargo package (outside the main workspace) built with [cargo-fuzz](https://github.com/rust-fuzz/cargo-fuzz) and libFuzzer. They need nightly Rust and Linux.

```sh
rustup toolchain install nightly
cargo install cargo-fuzz
scripts/fuzz.sh -t 600 hnsw          # one target for 10 minutes
scripts/fuzz.sh -t 60                # every target for a minute each
scripts/fuzz.sh -t 1800 -j 4 text    # 30 minutes on 4 cores
```

`scripts/fuzz.sh` builds the targets, seeds each corpus with valid files on first use (`fuzz/examples/seeds.rs`), runs the targets one after another and exits non-zero if any found a crash. Corpora and crash inputs go to `fuzz/work/` (or `$MUNINN_FUZZ_DIR`): `corpus/<target>/` and `artifacts/<target>/`. For every crash input the script also replays the input on its own and saves what it prints as `<input>.log` next to it (in `-fork` mode the panic message of the fuzzing process is otherwise lost); an input that replays clean failed only in the context of the run. To reproduce a crash, run the target binary on the input: `target/fuzz/x86_64-unknown-linux-gnu/release/<target> <crash-file>` (the whole-database and server targets are in `target/fuzz-nosan/`).

### Targets

| target | input | what it checks |
|---|---|---|
| `container` | any file | the shared container format: header, section table, footer, checksum |
| `flat` | flat vector index file | open, every vector, searches (with filters, NaN and infinite queries, huge `k`), with SQ8 and binary codes, write back and reopen, add vectors |
| `hnsw` | HNSW index file | the same for HNSW graphs, plus inserting into an opened index |
| `text` | text index file (format v1 and v2) | open, document lengths, BM25 search pruned and exhaustive, with filters and shared statistics, merge with renumbering, reopen |
| `payload` | stored records file | open, every record |
| `idmap` | id map file | open, every id both ways, numeric and string lookups |
| `filter_index` | payload filter index file | open, every filter kind on every field, estimates, merge, reopen |
| `manifest` | manifest file (checksum repaired) | decode, validate, encode and decode again |
| `tombstone` | tombstone file (checksum repaired) | read, no deleted bit outside the segment |
| `wal` | a structured case | writes a real log, damages it (flipped bytes, cuts, deleted, renamed and extra files), recovers it; records come back in order and unchanged, the repaired log accepts writes, and recovering again changes nothing |
| `engine_files` | file selector and damage | a small database with every kind of file (HNSW and flat segments, SQ8 and binary codes, text indexes, both id kinds, filters, tombstones, manifests, a log tail); one file is damaged (checksums repaired so the damage reaches the parsers), the database is opened, searched, written, flushed, compacted and reopened |
| `engine_wal` | log records | appends arbitrary records to a collection's log, so recovery decodes and applies them; then uses and reopens the collection |
| `filter_json` | filter JSON | parse, JSON round trip, schema check, and an in-memory and an on-disk filter index must agree on every result |
| `schema_json` | collection schema JSON | the library, server and filter parsers; an accepted schema round-trips and creates a working collection |
| `server` | HTTP request body | search, upsert, delete, NDJSON bulk import (delivered in chunks of a fuzzed size), collection creation and document lookup through the real router; a client's bytes must never get a 500, and accepted documents must be searchable, flushable and compactable |
| `auth` | credentials | through the real router with an access file (API keys, an identity provider, a trusted proxy): any bearer credential, token payloads and headers signed with the provider's key (so they reach the claim checks and the role rules), proxy identity headers, and whole access files; never a 500, and an admin-only route is never reached without an admin group in the credentials |
| `mcp` | MCP message | through `/mcp` of the real router with an access file: JSON-RPC messages and batches, both protocol eras (the `initialize` handshake, and 2026-07-28 requests with `_meta` and the matching headers, which the harness adds so fuzzed arguments reach the tools), every tool with fuzzed arguments, as a reader or a writer, with or without the read-only header; never a 500, every answer JSON, and a reader's call never changes the database |

File-format targets run under AddressSanitizer, since they reach the unsafe zero-copy and SIMD code; the whole-database, server, auth and mcp targets run without it, which is about four times faster.

Every crash found is fixed and its input kept as a regression test in the affected crate's tests, so it runs in every `cargo test`.

## Soak test

`crates/muninn/tests/soak.rs` runs writers, readers and a maintenance thread against two collections (exact and HNSW with SQ8 codes) for a time budget, in cycles that end with a clean close, a crash at a failpoint inside a flush or merge, or killing a child process that is writing. Every document is a function of its key and version, so each result can be checked: every hit is an allowed version of a live document with the exact payload, filters hold, vector scores are exact, exact searches miss nothing, searches return `k` hits whenever `k` unchanged documents match, and after each reopen every acknowledged write is there and no batch is half applied.

A short version (8 seconds) runs in every `cargo test`. The long version:

```sh
MUNINN_SOAK_SECS=3600 cargo test -p muninn-db --release --test soak -- --ignored soak_long --nocapture
```

`MUNINN_SOAK_SEED` replays a run, `MUNINN_SOAK_KEYS` sets the keys per writer (default 300).

## Scale test

`crates/muninn-bench/examples/scale.rs` builds a collection of many millions of synthetic vectors through the engine and measures ingest, disk, memory, recall and queries per second; its `query` step can run in a memory-limited cgroup to measure a collection that does not fit in memory. Results for 10 million vectors, and for the fuzzing and soak runs before 1.0, are in `crates/muninn-bench/results/2026-11-28-hardening/REPORT.md`.

## Writing harnesses

libFuzzer's timeout alarm (`SIGALRM`) is installed without `SA_RESTART`, so system calls made by a harness can fail with `EINTR` at any time, and some (`std::fs::copy`) are not retried by the standard library. Harness code wraps its own file operations in `util::io` (retries `EINTR`) and setup calls on valid data in `util::ok`; an engine call that fails with an interrupted system call is the environment, not the data under test, and is not treated as a finding (`util::interrupted`).
