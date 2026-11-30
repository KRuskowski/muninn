//! Documents, ids and search results.

use std::collections::BTreeMap;

/// A user-facing document id: a `u64` or a string.
///
/// `Id::from(7u64)`, `Id::from("doc-7")` and `"doc-7".into()` all work.
/// Numeric and string ids live in separate spaces: `7` and `"7"` are
/// different documents.
pub type Id = muninn_store::ExternalId;

/// One document: an id, an optional vector, named text fields and an
/// arbitrary JSON payload.
///
/// When the collection's schema has a vector field every document must
/// carry a vector of that dimension; otherwise none may. Text fields must
/// be declared in the schema; a document may leave any of them out.
///
/// Build documents with [`Document::new`] and the builder methods. More
/// parts may be added in minor versions, so the struct cannot be built
/// with a struct literal outside this crate.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct Document {
  /// The document's id. Upserting an existing id replaces the document.
  pub id: Id,
  /// The vector, for collections with a vector field.
  pub vector: Option<Vec<f32>>,
  /// Text per field name.
  pub text: BTreeMap<String, String>,
  /// Stored JSON, returned with results on request. `Null` stores
  /// nothing.
  pub payload: serde_json::Value,
}

impl Document {
  /// A document with only an id.
  pub fn new(id: impl Into<Id>) -> Self {
    Self {
      id: id.into(),
      vector: None,
      text: BTreeMap::new(),
      payload: serde_json::Value::Null,
    }
  }

  /// Sets the vector.
  pub fn vector(mut self, v: impl Into<Vec<f32>>) -> Self {
    self.vector = Some(v.into());
    self
  }

  /// Sets the text of `field`.
  pub fn text(
    mut self,
    field: impl Into<String>,
    text: impl Into<String>,
  ) -> Self {
    self.text.insert(field.into(), text.into());
    self
  }

  /// Sets the payload.
  pub fn payload(mut self, payload: serde_json::Value) -> Self {
    self.payload = payload;
    self
  }
}

/// One search result. More fields may be added in minor versions; build
/// one (for example in tests of code that consumes results) with
/// [`SearchHit::new`] and the builder methods.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct SearchHit {
  /// The document's id.
  pub id: Id,
  /// The final score, higher is better: the vector similarity for
  /// vector queries (see [`crate::Metric`]), BM25 for text queries, the
  /// fused score for hybrid queries (see [`crate::Fusion`]).
  pub score: f32,
  /// The vector similarity, when the vector part of the query found the
  /// document.
  pub vector_score: Option<f32>,
  /// The BM25 score, when the text part of the query found the document.
  pub text_score: Option<f32>,
  /// The stored payload, when the query asked for it
  /// ([`crate::Query::with_payload`]).
  pub payload: Option<serde_json::Value>,
}

impl SearchHit {
  /// A hit on `id` with final `score` and nothing else.
  pub fn new(id: impl Into<Id>, score: f32) -> Self {
    Self {
      id: id.into(),
      score,
      vector_score: None,
      text_score: None,
      payload: None,
    }
  }

  /// Sets [`SearchHit::vector_score`].
  pub fn vector_score(mut self, score: f32) -> Self {
    self.vector_score = Some(score);
    self
  }

  /// Sets [`SearchHit::text_score`].
  pub fn text_score(mut self, score: f32) -> Self {
    self.text_score = Some(score);
    self
  }

  /// Sets [`SearchHit::payload`].
  pub fn payload(mut self, payload: serde_json::Value) -> Self {
    self.payload = Some(payload);
    self
  }
}

/// Sizes and counters of one collection, for monitoring. More counters
/// may be added in minor versions.
#[derive(Clone, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct CollectionStats {
  /// Documents that can be found (not deleted or replaced).
  pub live_docs: u64,
  /// Deleted or replaced documents still taking space until compaction.
  pub deleted_docs: u64,
  /// Documents in memory, not yet written to a segment (live or not).
  pub memtable_docs: u64,
  /// Memtables waiting to be written to segments.
  pub pending_flushes: usize,
  /// Immutable on-disk segments.
  pub segments: Vec<SegmentStats>,
  /// Log sequence number of the last applied write.
  pub last_lsn: u64,
  /// Every write up to this log sequence number is on stable storage.
  pub durable_lsn: u64,
  /// Every write up to this log sequence number is in segments.
  pub checkpoint_lsn: u64,
  /// Bytes of segment files memory-mapped (all of them; documents in
  /// memtables are not included).
  pub mapped_bytes: u64,
  /// Bytes of `mapped_bytes` in RAM right now. Searches that touch the
  /// rest wait for the disk. On Linux and other Unix systems this is the
  /// part in the OS page cache; on Windows the part in this process's
  /// working set. See [`crate::Options::preload`]. `None` from
  /// [`crate::Collection::stats_without_residency`], and when the OS
  /// could not say (unknown, not zero).
  pub resident_bytes: Option<u64>,
  /// Bytes of `mapped_bytes` locked in RAM
  /// ([`crate::Options::lock_memory`]). Below `mapped_bytes` with
  /// `lock_memory` only when a segment written since the open could not
  /// be locked (the limit was reached).
  pub locked_bytes: u64,
}

/// Counters of a collection's background work and disk use since it was
/// opened, for monitoring (see [`crate::Collection::metrics`]). More
/// counters may be added in minor versions.
#[derive(Clone, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct CollectionMetrics {
  /// Memtables written to segments.
  pub flushes: u64,
  /// Time spent on them, in seconds.
  pub flush_seconds: f64,
  /// Flush attempts that failed (each is retried).
  pub flush_failures: u64,
  /// Merges of segments (background and explicit compaction).
  pub compactions: u64,
  /// Time spent on them, in seconds.
  pub compaction_seconds: f64,
  /// Merges that failed.
  pub compaction_failures: u64,
  /// Bytes of the live segments' files on disk.
  pub segment_bytes: u64,
  /// Bytes of the write-ahead log on disk.
  pub wal_bytes: u64,
  /// Bytes appended to the write-ahead log.
  pub wal_appended_bytes: u64,
  /// Write-ahead log fsyncs.
  pub wal_syncs: u64,
  /// The collection refuses writes after a disk failure until it is
  /// reopened.
  pub refusing_writes: bool,
}

/// One segment, as reported by [`CollectionStats`]. More counters may be
/// added in minor versions.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct SegmentStats {
  /// Segment id (unique within the collection, never reused).
  pub id: u64,
  /// Documents in the segment, deleted ones included.
  pub docs: u64,
  /// Deleted documents.
  pub deleted: u64,
  /// `"hnsw"`, `"flat"` or `"none"` (no vector field).
  pub vector_index: &'static str,
}

impl Default for SegmentStats {
  /// An empty segment without a vector index (`vector_index` `"none"`).
  fn default() -> Self {
    Self {
      id: 0,
      docs: 0,
      deleted: 0,
      vector_index: "none",
    }
  }
}
