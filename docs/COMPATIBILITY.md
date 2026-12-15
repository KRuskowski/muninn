# Compatibility

What muninn promises from 1.0.0 on, and how the project keeps those promises. In short: within 1.x, code written against muninn keeps compiling, HTTP clients keep working, and every version reads the data of every earlier 1.x version.

| | promise within 1.x | guarded by |
|---|---|---|
| Rust API | no breaking changes (semver) | `cargo semver-checks` in CI, against the last release tag |
| HTTP API | `/v1` keeps working; only additions | `crates/muninn-server/tests` |
| command line | commands, options and exit codes keep working | `crates/muninn-server/tests/cli.rs` |
| data files | every 1.x version reads data written by any earlier 1.x version | golden files, `crates/muninn/tests/compat.rs` |
| downgrade | not supported; an older version refuses newer data and leaves it intact (see "Downgrading") | `crates/muninn/tests/compat.rs` |
| platforms | Linux x86-64, Linux ARM64, Windows x86-64 | CI |

## Versions

muninn follows [Semantic Versioning](https://semver.org/). All published crates share one version number and are released together:

| crate | what it is |
|---|---|
| `muninn-db` (imported as `muninn`) | the database: start here |
| `muninn-server` | the `muninn` command and the HTTP server, also usable as a library |
| `muninn-core`, `muninn-simd`, `muninn-vector`, `muninn-text`, `muninn-store`, `muninn-filter`, `muninn-embed` | the building blocks `muninn-db` is made of: the file container, distance kernels, vector indexes, text indexes, storage, payload filters and text embedding models |

`muninn-bench` is not published. The Python package `muninn-db` (import `muninn_db`) runs the same engine and reads and writes the same files, so the data guarantees below apply to it as well; its Python API is described in its own documentation.

- A **patch** release (1.0.1) fixes bugs. It does not change the public API, the HTTP API, or any file format.
- A **minor** release (1.1.0) adds features. It may add to the APIs, raise the minimum Rust version, and write new versions of file formats (which older versions then cannot read; see "Downgrading").
- A **major** release (2.0.0) may break any of this. Its changelog lists every break and how to adapt.

## Rust API

**Covered:** the public API of every published crate listed above, under Cargo's rules for what counts as a breaking change ([the Cargo book's SemVer chapter](https://doc.rust-lang.org/cargo/reference/semver.html)). Most programs only need `muninn-db`: everything a database user touches is re-exported at its crate root (`muninn::Database`, `muninn::Schema`, `muninn::Filter`, `muninn::Error`, ...). The building-block crates are also reachable as modules (`muninn::vector`, `muninn::text`, ...) and are covered too, but they are lower level: use them to build your own indexes on muninn's file format, not to talk to a database.

**Not covered:**

- items hidden from the documentation (`#[doc(hidden)]`), such as the fault-injection hooks `Options::failpoint` and `Failpoint` used by muninn's crash tests and the backup test hook `Options::backup_hold` and `BackupHold`;
- the text of error messages and of `Debug` output (match on `Error` kinds, not on strings);
- which documents an approximate (HNSW, quantised) search returns beyond its documented accuracy: a release may make approximate search faster or more accurate, which changes which near neighbours it finds; exact searches and text searches return the same documents and scores;
- the last bits of floating-point scores and of stored cosine vectors (merging segments normalises cosine vectors again, which can move their last bit), and the speed and memory use of any operation;
- default values of tuning settings (`Options`, `ServerConfig`): a minor release may change them, and says so in the changelog. Settings you set explicitly keep their meaning.

### Types that grow

Some types are marked `#[non_exhaustive]` so that later 1.x versions can extend them without breaking your code:

| kind | types | what this means for your code |
|---|---|---|
| settings and requests | `Options`, `Schema`, `VectorField`, `FieldSpec`, `Embedding`, `embed::ModelSettings`, `Document`, `muninn_server::ServerConfig`, and in the building blocks `HnswParams`, `SearchParams`, `AnalyzerConfig`, `WalOptions`, `SegmentEntry`, `Manifest` | build them with their constructors and builder methods (`Options::default().memtable_max_docs(100_000)`, `Document::new(id).vector(v)`, `FieldSpec::new(name, kind)`) or by assigning fields (`opts.auto_compact = false`); struct literals and `..Default::default()` do not compile outside muninn |
| results and statistics | `embed::KnownModel`, `embed::ModelFile`, `SearchHit`, `CollectionStats`, `SegmentStats`, `HnswStats`, `Recovery`, `Truncation`, `WalStats`, `Tombstones` | read fields freely; new fields may appear |
| choices | `Error`, `Fusion`, `Pooling`, `IndexKind`, `FieldKind`, `Quantization`, `StemmerChoice`, `Durability`, `Filter`, `filter::Value`, `filter::FieldType`, `FilterStrategy`, `Isa`, `Advice`, `muninn_server::ErrorCode` | a `match` needs a `_ =>` arm; constructing variants works as usual |
| `IndexKind::Hnsw` | its fields | build it with `IndexKind::hnsw(m, ef_construction)`; patterns need `..` (`IndexKind::Hnsw { m, .. }`) |

Before 1.0.0 these types could be built with struct literals; see the changelog for the replacements. Result types have constructors too, for code that wants to build them in its own tests: `SearchHit::new(id, score)` with `vector_score`, `text_score` and `payload` setters, and `Default` for `CollectionStats`, `SegmentStats` and `HnswStats`.

Builder methods follow one rule: a method that sets a setting takes `self`, returns `Self` and is named exactly like the setting (`Options::memtable_max_docs`, `Schema::analyzer`, `VectorField::quantization`, `Query::k`, `ServerConfig::allow_host` adds one host). The `with_` prefix is kept for constructors (`AlignedBuf::with_capacity`, `Analyzer::with_stemmer`) and for the query setting whose name is `with_payload` (as in the HTTP API).

A few enums are deliberately closed: `Metric` (L2, dot, cosine), the document id `Id` (`U64`, `Str`) and `IdRef`. Matching them exhaustively is fine; a new metric or id kind would come with a major release.

### Minimum supported Rust version

The minimum supported Rust version (MSRV) is the `rust-version` in `Cargo.toml`, currently 1.89; CI builds every published crate with it. A minor release may raise it, to a Rust release that is at least six months old; a patch release never does. Each raise is announced in the changelog. muninn itself is developed and tested with the toolchain in `rust-toolchain.toml`.

### How breaking changes are caught

CI runs [`cargo semver-checks`](https://github.com/obi1kenobi/cargo-semver-checks) on every pull request, comparing every published crate with the last release tag (`v*`). A breaking change fails the check unless the version in `Cargo.toml` was raised to the next major version. Every public item is documented (the `missing_docs` lint is an error in CI).

## HTTP API

The HTTP API (`docs/API.md`) is versioned by its path prefix. Within 1.x, every endpoint under `/v1` keeps its meaning:

- existing request fields, query parameters and response fields keep their names, types and meaning;
- a release may add endpoints, optional request fields, response fields and error codes. Clients must ignore response fields they do not know and treat an unknown error `code` by its HTTP status;
- the error body keeps its shape, `{"error": {"code": "...", "message": "..."}}`, and the documented codes keep their HTTP statuses. Messages are for people and may change;
- limits and timeouts are settings: their defaults may change in a minor release (announced in the changelog); values you set keep working.

A change that would break `/v1` clients needs a new prefix (`/v2`), served next to `/v1` for the rest of 1.x.

## Command line

The `muninn` command's subcommands, options, environment variables (`MUNINN_API_KEY`, `MUNINN_AUTH_CONFIG`, `MUNINN_ISA`, `MUNINN_MODELS`, `ORT_DYLIB_PATH`) and exit codes (0 for success, 1 for errors, 2 for usage errors, 130 when `serve` is stopped by a third Ctrl-C) keep working within 1.x; new options may appear. JSON printed by `muninn search` and `muninn stats` follows the HTTP API's rules (fields may be added). Progress and log messages are for people and may change. The access file (`--auth-config`, see `docs/access.example.toml`) keeps its meaning within 1.x: later versions may add settings, and a file that loads keeps granting the same permissions. The fields of the audit log lines (target `muninn::audit`) may grow but keep their names.

## Data files

The files muninn writes are specified in `docs/FORMAT.md`. They are the same on every supported platform: a data directory can be copied between Linux and Windows, x86-64 and ARM64.

### Upgrading

Every 1.x version reads data written by every earlier 1.x version: open the directory with the new version, nothing else is needed. Files are never converted in place. A newer version may write some files in a newer format when it saves new data, flushes or compacts; files it does not touch stay as they are and keep working.

Back up before upgrading: run `flush` (or stop the server), then copy the data directory.

### Downgrading

Going back to an older version is not supported in general. It works as long as the newer version wrote nothing in a newer format; the changelog says when a release starts writing a new format ("older versions cannot open ..."). If the data contains a file or a log record in a newer format, every release from 1.0.0 on refuses to open that collection with an `unsupported` error naming the collection and what is newer ("written by a newer muninn"): open it with the newer version again, or restore the backup. Other collections of the database open normally. Nothing the collection's data consists of is changed: from 1.1 on the refusal comes before anything on disk is touched; 1.0 may first delete files that an interrupted flush or merge left behind uncommitted (files no saved state refers to, which the newer version would delete as well).

Data written by 1.1 that 1.0 cannot open: a collection whose write-ahead log still holds a combined write (`Collection::write` with both deletes and upserts, `POST .../documents:write`). The log only holds what was written since the last flush, and closing a database does not flush: before going back to 1.0, call `flush` (or `compact`) on every collection that received combined writes, then close it. 1.0's `muninn check` reports such a log record as a problem (a record it cannot decode); 1.1's says the record is from a newer format and nothing is damaged. The segment metadata 1.1 adds (`first_lsn`, see `docs/FORMAT.md`) and the turnstile file `LOCK.turn` are ignored by 1.0.

Data written by 1.3 that earlier versions cannot open: a collection with an embedding model (its schema has format 2). Every earlier release refuses that collection as written by a newer muninn and leaves it unchanged; collections without a model keep schema format 1 and open as before.

What 1.x does not promise about embeddings: the last bits of computed vectors may differ between processors, thread counts and ONNX Runtime versions (a release may ship a newer ONNX Runtime and says so in the changelog), as with stored cosine vectors; their agreement with the reference implementations (cosine at least 0.999 on muninn's test texts) is kept. The table of known models may grow, and a known model's pinned files never change within 1.x.

### Guards

`tests/data/golden/<version>/` holds a small database written by that version: collections with every vector index kind (flat and HNSW, each without compression, with one-byte and with one-bit compression), text fields, payload filters, deletes, replaced documents and an unflushed write-ahead log, together with every document and search result that version read back from it. On every build, on Linux and Windows, `crates/muninn/tests/compat.rs` checks that the current code:

- opens every file of every golden directory through the crate that owns its format, with intact checksums and the recorded contents;
- opens every golden database and returns every recorded document, statistic and search result;
- can write to, compact and reopen every golden database;
- writes exactly the formats of the newest golden directory, so that a format change cannot ship without a new golden directory;
- refuses data from a newer version (a newer manifest, log or index file, unknown manifest keys or segment file roles) without changing it;
- refuses, rather than silently drops, a log file whose header is damaged.

`the_newest_golden_directory_covers_every_layout` makes sure the newest golden directory keeps containing every layout the formats allow (for example text postings with full blocks, payload postings both as lists and as bitsets, id maps with mixed ids, and each kind of vector compression), and the format check compares the section tags of every file as well as version numbers, so a section added without a version bump is caught too.

Golden directories are added, never changed or removed, within 1.x.

### Changing a format (for contributors)

1. Bump the version constant of the format (see the table in `docs/FORMAT.md`). Never change what an existing version means, and never change the parts listed under "Frozen for 1.x" there. A new format of the records inside a file (stored records) comes with a new version of the file (`PAYLOAD_VERSION`), since records are only checked when they are read.
2. Keep reading every version written by any earlier 1.x release. The reader must accept the old layout explicitly: missing sections or fields of old versions take the meaning they had.
3. A higher version than the reader knows is `Error::Unsupported`, never damage: the reader must not skip, repair or delete the file. This is what makes older releases refuse newer data safely.
4. Generate a golden directory for the release that introduces the format: `cargo run -p muninn-db --example golden -- tests/data/golden/<version>` from the repository root, and commit it. `this_version_writes_the_formats_of_the_newest_golden_directory` fails until you do.
5. Update `docs/FORMAT.md`, and add a changelog line saying that older versions cannot open data written or compacted by this version.

A format change is a minor release at the least, never a patch release. Dropping the ability to read a format is a major release, and comes with a documented way to convert old data.

## Platforms

Supported, built and tested in CI:

- Linux on x86-64 and on ARM64 (AArch64),
- Windows on x86-64.

Embedding models run on ONNX Runtime, which the release archives, the Docker image and the wheels ship for each of these platforms (Microsoft's release library, one pinned version, `scripts/onnxruntime.pins`); on Windows the archive and the wheel also carry the Visual C++ runtime files it needs. The `muninn-db` crate loads it at run time and links nothing: programs using its `embed` feature provide ONNX Runtime 1.17 or newer themselves (beside the program, or `ORT_DYLIB_PATH`).

muninn chooses the fastest instructions the processor offers at run time (AVX-512 or AVX2 on x86-64, NEON on ARM64) and falls back to portable code on any other x86-64 or ARM64 processor; `MUNINN_ISA` limits the choice. Big-endian processors are not supported: muninn does not compile for them, because its files are read in place as little-endian data. macOS is not a supported platform: it may build and work, but it is not tested and problems specific to it are not treated as bugs.
