//! muninn: an embedded vector database and full-text search engine.
//!
//! muninn stores documents that carry a vector, text fields and a JSON
//! payload in a local directory, and finds them by vector similarity, by
//! keyword relevance (BM25), or by both at once (hybrid search), with
//! filters on payload fields. It runs inside your process; every write
//! goes to a write-ahead log first.
//!
//! The package is published as `muninn-db` and imported as `muninn`:
//!
//! ```toml
//! [dependencies]
//! muninn-db = "1"
//! ```
//!
//! The [user guide](https://kruskowski.github.io/muninn/) explains the
//! concepts, tuning and operations; `crates/muninn/examples/` in the
//! repository holds complete programs.
//!
//! # Example
//!
//! ```
//! use muninn::{
//!   Database, Document, FieldSpec, Filter, Metric, Options, Query, Schema,
//!   VectorField,
//! };
//! use serde_json::json;
//!
//! # fn main() -> muninn::Result<()> {
//! # let dir = std::env::temp_dir()
//! #   .join(format!("muninn-doc-lib-{}", std::process::id()));
//! # let _ = std::fs::remove_dir_all(&dir);
//! // A database is a directory; a collection has a fixed schema.
//! let db = Database::open(&dir, Options::default())?;
//! let docs = db.create_collection(
//!   "docs",
//!   Schema::vector(VectorField::hnsw(3, Metric::Cosine))
//!     .text_fields(["title"])
//!     .filterable(FieldSpec::keyword("lang")),
//! )?;
//!
//! // Each upsert is one atomic batch, searchable and on disk on return.
//! docs.upsert(&[
//!   Document::new("a")
//!     .vector([0.9, 0.1, 0.0])
//!     .text("title", "an embedded database")
//!     .payload(json!({"lang": "en"})),
//!   Document::new("b")
//!     .vector([0.1, 0.9, 0.0])
//!     .text("title", "eine Datenbank")
//!     .payload(json!({"lang": "de"})),
//! ])?;
//!
//! // Vector and keyword search at once, only English documents.
//! let hits = docs.search(
//!   &Query::hybrid([1.0, 0.0, 0.0], "database")
//!     .k(10)
//!     .filter(Filter::eq("lang", "en"))
//!     .with_payload(true),
//! )?;
//! assert_eq!(hits.len(), 1);
//! assert_eq!(hits[0].id, "a".into());
//! # drop(docs);
//! # drop(db);
//! # let _ = std::fs::remove_dir_all(&dir);
//! # Ok(())
//! # }
//! ```
//!
//! # Main types
//!
//! - [`Database`]: a directory of collections, open in one process at a
//!   time. [`Options`] sets [`Durability`], memory limits and background
//!   merging for all of them.
//! - [`Collection`]: a cheap, cloneable handle used from any number of
//!   threads: [`Collection::upsert`], [`Collection::delete`],
//!   [`Collection::get`], [`Collection::search`], [`Collection::flush`],
//!   [`Collection::compact`] and [`Collection::stats`].
//! - [`Schema`]: what a collection's documents contain, fixed at
//!   creation: a [`VectorField`] (dimensions, [`Metric`], [`IndexKind`],
//!   [`Quantization`]), text fields with an [`AnalyzerConfig`], and
//!   filterable payload fields ([`FieldSpec`]).
//! - [`Document`]: an [`Id`] (a number or a string), a vector, text
//!   fields and a JSON payload.
//! - [`Query`]: a vector, keyword or hybrid search with `k`, a payload
//!   [`Filter`], an [`IdFilter`], [`Fusion`] for hybrid results and
//!   tuning parameters; it returns [`SearchHit`]s, best first.
//! - [`Error`]: every failure. It is non-exhaustive: match it with a
//!   catch-all arm.
//!
//! The component crates are re-exported as [`muninn::core`](crate::core),
//! [`muninn::simd`](crate::simd), [`muninn::vector`](crate::vector),
//! [`muninn::text`](crate::text), [`muninn::filter`](crate::filter) and
//! [`muninn::store`](crate::store) for advanced use, such as using an
//! index on its own.
//!
//! # How it works
//!
//! A [`Collection`] keeps recent writes in memory (a *memtable*: exact
//! vectors plus an in-memory text index) and everything older in
//! immutable on-disk *segments* (HNSW or flat vector index, one inverted
//! index per text field, stored documents, id map), all memory-mapped.
//! Every write is first recorded in a write-ahead log. Full memtables are
//! written to segments in the background; segments are merged in the
//! background too. Searches run on an immutable snapshot, in parallel
//! over all parts, and never block or get blocked by flushes and merges.
//! See `docs/ARCHITECTURE.md` for the design.

// Every public item is documented. A warning locally; CI and
// scripts/check.sh run clippy with `-D warnings`, which makes it an error.
#![warn(missing_docs)]

mod arena;
mod backup;
mod check;
mod codec;
mod collection;
mod database;
mod embedder;
mod idfilter;
mod memory;
mod memtable;
mod options;
mod query;
mod scan;
mod schema;
mod search;
mod segment;
mod types;
mod version;

// The component crates, for building on the pieces directly (index files,
// kernels, the log). Everything a database user needs is re-exported at
// the crate root below.
pub use muninn_core as core;
/// Text embedding models: the known models and, with the `embed`
/// feature, [`embed::Embedder`] to turn text into vectors without a
/// collection.
pub use muninn_embed as embed;
pub use muninn_filter as filter;
pub use muninn_simd as simd;
pub use muninn_store as store;
pub use muninn_text as text;
pub use muninn_vector as vector;

pub use backup::{
  BACKUP_INFO, BackupOptions, BackupReport, CollectionBackup,
  INCOMPLETE_MARKER, RestoreReport, backup_offline, restore,
};
pub use check::{CheckReport, CollectionCheck, check};
pub use collection::Collection;
pub use database::Database;
pub use idfilter::{IdFilter, IdRef};
pub use muninn_filter::Filter;
#[doc(hidden)]
pub use options::{BackupHold, Failpoint};
pub use options::{Durability, Options, PreloadCallback, PreloadProgress};
pub use query::{Fusion, Query};
pub use scan::{Scan, ScanCursor, ScanPage};
pub use schema::{
  Embedding, FieldKind, FieldSpec, IndexKind, Schema, VectorField,
};
pub use types::{
  CollectionMetrics, CollectionStats, Document, Id, SearchHit, SegmentStats,
};

pub use muninn_core::{Error, Metric, Result};
pub use muninn_embed::{ModelHashes, Pooling};
pub use muninn_text::{AnalyzerConfig, StemmerChoice};
pub use muninn_vector::Quantization;
