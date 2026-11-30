//! Scans: every live document of a collection in write order, read
//! lazily from one snapshot.
//!
//! A [`Scan`] holds an `Arc` of the version that was current when it
//! began and walks its sources in order (segments oldest first, then the
//! frozen memtables, then the active one), testing each doc against the
//! payload filter and the version's tombstones, as a search does.
//! Segments are immutable and memory-mapped, so they are read without any
//! lock. A memtable only ever grows and its docs below the version's
//! visible length never change, so a scan reads it in short pieces, each
//! under the memtable's read lock for just long enough to copy a few
//! stored records: a writer waits at most for one such piece, never for
//! the whole scan. Documents are built (records decoded, payloads parsed)
//! outside every lock, [`BATCH`] at a time, which bounds the memory a scan
//! holds besides its snapshot.
//!
//! # Cursors
//!
//! A [`ScanCursor`] marks a position in write order without holding a
//! snapshot, so a scan can continue in a later call (the HTTP server pages
//! through collections this way). It names the source of the next doc and
//! the doc's number in it:
//!
//! - a segment by its id, which is never reused and whose doc numbers
//!   never change;
//! - a memtable by its id and the collection's `epoch` (memtable ids
//!   restart at every open). A memtable keeps its doc numbers when it is
//!   flushed, so a cursor into a flushed memtable continues in the segment
//!   made from it ([`Segment::from_mem`]).
//!
//! When the named source is gone (merged into another segment, or a
//! memtable from before a reopen), the cursor falls back on its `lo`: the
//! first LSN of the source it named. Every source has such a boundary
//! (`Memtable::first_lsn`, [`Segment::first_lsn`]): all documents of
//! earlier sources were written by records before it. Sources keep their
//! order and merges only join neighbours, so the docs at or after the
//! cursor are all in the last source whose boundary is at or below `lo`,
//! or later; the scan restarts at the beginning of that source. Documents
//! of that source before the old position come again (after a full
//! compaction that can be the whole collection), none are skipped.
//! A segment written before muninn 1.1 has no recorded boundary; it counts
//! as starting where the nearest earlier source with one starts (or at
//! the very beginning), which again only repeats documents.

use std::collections::VecDeque;
use std::fmt;
use std::str::FromStr;
use std::sync::Arc;

use muninn_core::{DocId, Error, Result};

use crate::collection::Collection;
use crate::idfilter::{Selection, SourceRef};
use crate::memtable::read;
use crate::search::build_doc;
use crate::types::{Document, Id};
use crate::version::{Source, Version};

/// Documents built per refill of a scan's buffer, and the most stored
/// records copied under one memtable lock.
const BATCH: usize = 64;

#[cfg(test)]
thread_local! {
  /// Runs before each memtable document is built (unit tests only), so a
  /// test can write while a scan is inside a piece.
  static BEFORE_MEM_BUILD: std::cell::RefCell<Option<Box<dyn FnMut()>>> =
    const { std::cell::RefCell::new(None) };
}

/// Where a scan continues: see the module docs. Opaque; its text form
/// (`Display`, `FromStr`) is what the HTTP API hands out.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScanCursor {
  key: SourceKey,
  /// The next doc to look at in that source.
  doc: DocId,
  /// The first LSN of that source (or the nearest known boundary before
  /// it).
  lo: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum SourceKey {
  Seg(u64),
  Mem { epoch: u64, id: u64 },
}

const CURSOR_VERSION: &str = "1";

impl fmt::Display for ScanCursor {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match self.key {
      SourceKey::Seg(id) => {
        write!(f, "{CURSOR_VERSION}.s.{id}.{}.{}", self.doc, self.lo)
      }
      SourceKey::Mem { epoch, id } => write!(
        f,
        "{CURSOR_VERSION}.m.{epoch:x}.{id}.{}.{}",
        self.doc, self.lo
      ),
    }
  }
}

impl FromStr for ScanCursor {
  type Err = Error;

  /// Parses a cursor printed by `Display`; anything else is
  /// `InvalidArgument`.
  fn from_str(s: &str) -> Result<ScanCursor> {
    let bad = || Error::invalid(format!("invalid scan cursor {s:?}"));
    let parts: Vec<&str> = s.split('.').collect();
    let num = |p: &str| p.parse::<u64>().map_err(|_| bad());
    let (key, rest) = match parts.as_slice() {
      [CURSOR_VERSION, "s", id, rest @ ..] => (SourceKey::Seg(num(id)?), rest),
      [CURSOR_VERSION, "m", epoch, id, rest @ ..] => (
        SourceKey::Mem {
          epoch: u64::from_str_radix(epoch, 16).map_err(|_| bad())?,
          id: num(id)?,
        },
        rest,
      ),
      _ => return Err(bad()),
    };
    let [doc, lo] = rest else {
      return Err(bad());
    };
    let doc = DocId::try_from(num(doc)?).map_err(|_| bad())?;
    Ok(ScanCursor {
      key,
      doc,
      lo: num(lo)?,
    })
  }
}

/// One page of a paged scan; see [`Collection::scan_page`].
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub struct ScanPage {
  /// The documents, in write order.
  pub documents: Vec<Document>,
  /// Where the next page starts, or `None` when the scan reached the end.
  pub next: Option<ScanCursor>,
}

/// The documents of a collection in write order, read from one snapshot;
/// see [`Collection::scan`]. Yields `Err` once and then ends if reading
/// fails (or the collection is dropped).
pub struct Scan {
  coll: Collection,
  v: Arc<Version>,
  filter: Option<crate::Filter>,
  /// The current source, and the next doc to look at in it.
  view: usize,
  doc: DocId,
  /// The filter evaluated on `view` (`None`: not yet, or no filter).
  sel: Option<Selection<'static>>,
  /// Built documents, with their source and doc number.
  buf: VecDeque<(usize, DocId, Document)>,
  /// Source and doc number of the last document returned.
  last: Option<(usize, DocId)>,
  /// Where the scan started, for [`Scan::cursor`] before any document.
  start: (usize, DocId),
  done: bool,
}

impl fmt::Debug for Scan {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    f.debug_struct("Scan")
      .field("collection", &self.coll.name())
      .field("view", &self.view)
      .field("doc", &self.doc)
      .finish()
  }
}

impl Scan {
  /// A scan of `coll` from the beginning, or from `cursor`.
  pub(crate) fn new(
    coll: &Collection,
    filter: Option<&crate::Filter>,
    cursor: Option<&ScanCursor>,
  ) -> Result<Scan> {
    let core = coll.core();
    core.check_live()?;
    if let Some(f) = filter {
      core.filter_schema.check(f)?;
    }
    let v = core.snapshot();
    let (view, doc) = match cursor {
      Some(c) => resolve(&v, core.epoch, c),
      None => (0, 0),
    };
    Ok(Scan {
      coll: coll.clone(),
      v,
      filter: filter.cloned(),
      view,
      doc,
      sel: None,
      buf: VecDeque::new(),
      last: None,
      start: (view, doc),
      done: false,
    })
  }

  /// A cursor for continuing after the documents returned so far (with
  /// [`Collection::scan_from`] or [`Collection::scan_page`]), in this
  /// process or another one that opens the same collection.
  pub fn cursor(&self) -> ScanCursor {
    let (view, doc) = match self.last {
      Some((view, doc)) => (view, doc + 1),
      None => self.start,
    };
    cursor_at(&self.v, self.coll.core().epoch, view, doc)
  }

  /// Whether another document follows; moves to it without building it.
  pub(crate) fn has_more(&mut self) -> Result<bool> {
    Ok(!self.buf.is_empty() || self.seek()?)
  }

  /// Whether doc `d` of the current source is live and passes the filter.
  fn passes(&self, d: DocId) -> bool {
    let w = &self.v.views[self.view];
    d < w.len
      && !w.is_deleted(d)
      && self.sel.as_ref().is_none_or(|s| s.matches(d))
  }

  /// Evaluates the filter on the current source if not done yet.
  fn select(&mut self) -> Result<()> {
    let (Some(f), None) = (&self.filter, &self.sel) else {
      return Ok(());
    };
    let w = &self.v.views[self.view];
    let sel = match &w.src {
      Source::Seg(seg) => SourceRef::Seg(seg).payload(f)?,
      Source::Mem(m) => {
        let g = read(&m.inner);
        SourceRef::Mem(&g, w.len).payload(f)?
      }
    };
    self.sel = Some(sel);
    Ok(())
  }

  /// Moves to the next passing doc at or after the current position;
  /// `false` at the end.
  fn seek(&mut self) -> Result<bool> {
    while self.view < self.v.views.len() {
      let len = self.v.views[self.view].len;
      if self.doc < len {
        self.select()?;
        while self.doc < len {
          if self.passes(self.doc) {
            return Ok(true);
          }
          self.doc += 1;
        }
      }
      self.view += 1;
      self.doc = 0;
      self.sel = None;
    }
    Ok(false)
  }

  /// Builds up to [`BATCH`] documents into the buffer.
  fn fill(&mut self) -> Result<()> {
    self.coll.core().check_live()?;
    while self.buf.len() < BATCH && self.seek()? {
      let view = self.view;
      let want = BATCH - self.buf.len();
      // Passing docs of this source from the current position on.
      let mut docs = Vec::with_capacity(want);
      let len = self.v.views[view].len;
      while docs.len() < want && self.doc < len {
        if self.passes(self.doc) {
          docs.push(self.doc);
        }
        self.doc += 1;
      }
      let core = self.coll.core();
      match &self.v.views[view].src {
        Source::Seg(seg) => {
          for d in docs {
            let id = seg.ids.external_id(d)?.into_owned();
            let vec = seg.vectors.as_ref().map(|x| x.vector(d));
            let doc = build_doc(core, &id, vec, seg.stored.get(d)?)?;
            self.buf.push_back((view, d, doc));
          }
        }
        Source::Mem(m) => {
          // Only the copies happen under the lock.
          let mut raw: Vec<(DocId, Id, Vec<u8>)> =
            Vec::with_capacity(docs.len());
          {
            let g = read(&m.inner);
            for d in docs {
              let id = g
                .ids
                .external_id(d)
                .ok_or_else(|| Error::corrupt("memtable doc without id"))?
                .into_owned();
              let rec = g
                .stored
                .get(d)
                .ok_or_else(|| Error::corrupt("memtable doc without record"))?;
              raw.push((d, id, rec.to_vec()));
            }
          }
          for (d, id, rec) in raw {
            #[cfg(test)]
            BEFORE_MEM_BUILD.with_borrow_mut(|h| {
              if let Some(h) = h {
                h();
              }
            });
            let vec = m.vectors.as_ref().map(|a| a.row(d as usize));
            let doc = build_doc(core, &id, vec, &rec)?;
            self.buf.push_back((view, d, doc));
          }
        }
      }
    }
    Ok(())
  }
}

impl Iterator for Scan {
  type Item = Result<Document>;

  fn next(&mut self) -> Option<Result<Document>> {
    if self.done {
      return None;
    }
    if self.buf.is_empty()
      && let Err(e) = self.fill()
    {
      self.done = true;
      self.buf.clear();
      return Some(Err(e));
    }
    match self.buf.pop_front() {
      Some((view, d, doc)) => {
        self.last = Some((view, d));
        Some(Ok(doc))
      }
      None => {
        self.done = true;
        None
      }
    }
  }
}

/// The boundary of view `i` if recorded: see the module docs.
fn known_lo(v: &Version, i: usize) -> Option<u64> {
  match &v.views[i].src {
    Source::Seg(s) => s.first_lsn,
    Source::Mem(m) => Some(m.first_lsn),
  }
}

/// The cursor for doc `doc` of view `view` (`view` may be one past the
/// last view: the end).
fn cursor_at(v: &Version, epoch: u64, view: usize, doc: DocId) -> ScanCursor {
  // Past the end of a source is the start of the next one, so the cursor
  // stays valid when that source is merged away. The active memtable is
  // last, and a cursor at its end waits for its later documents.
  let (view, doc) = match v.views.get(view) {
    Some(w) if doc >= w.len && view + 1 < v.views.len() => (view + 1, 0),
    Some(_) => (view, doc),
    None => {
      let last = v.views.len() - 1;
      (last, v.views[last].len)
    }
  };
  let lo = (0..=view).rev().find_map(|i| known_lo(v, i)).unwrap_or(0);
  let key = match &v.views[view].src {
    Source::Seg(s) => SourceKey::Seg(s.id),
    Source::Mem(m) => SourceKey::Mem { epoch, id: m.id },
  };
  ScanCursor { key, doc, lo }
}

/// Where `c` continues in version `v`: see the module docs.
fn resolve(v: &Version, epoch: u64, c: &ScanCursor) -> (usize, DocId) {
  for (i, w) in v.views.iter().enumerate() {
    let same = match (&c.key, &w.src) {
      (SourceKey::Seg(id), Source::Seg(s)) => s.id == *id,
      (SourceKey::Mem { epoch: e, id }, Source::Mem(m)) => {
        *e == epoch && m.id == *id
      }
      (SourceKey::Mem { epoch: e, id }, Source::Seg(s)) => {
        *e == epoch && s.from_mem == Some(*id)
      }
      (SourceKey::Seg(_), Source::Mem(_)) => false,
    };
    if same {
      return (i, c.doc);
    }
  }
  let start = (0..v.views.len())
    .rev()
    .find(|&i| known_lo(v, i).is_some_and(|lo| lo <= c.lo))
    .unwrap_or(0);
  (start, 0)
}

#[cfg(test)]
mod tests {
  use std::cell::Cell;
  use std::rc::Rc;
  use std::sync::mpsc;
  use std::time::Duration;

  use super::*;
  use crate::{Database, Options, Schema};

  /// Documents of a memtable are built outside its lock: an upsert into
  /// that memtable finishes while a scan is between copying a piece of it
  /// and building the piece's documents. A writer that waits for the scan
  /// would wait forever (the scan waits for it); the timeout only tells
  /// that apart from a slow machine.
  #[test]
  fn scan_does_not_build_documents_under_the_memtable_lock() {
    let dir = std::env::temp_dir()
      .join(format!("muninn-scan-lock-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let db = Database::open(&dir, Options::default()).unwrap();
    let c = db.create_collection("c", Schema::text(["body"])).unwrap();
    let docs: Vec<Document> = (0..100u64)
      .map(|i| Document::new(i).text("body", format!("doc {i}")))
      .collect();
    c.upsert(&docs).unwrap();
    let waited = Rc::new(Cell::new(None));
    let hook = {
      let (c, waited) = (c.clone(), waited.clone());
      move || {
        if waited.get().is_some() {
          return;
        }
        let (tx, rx) = mpsc::channel();
        let c = c.clone();
        std::thread::spawn(move || {
          c.upsert(&[Document::new(1000u64).text("body", "new")])
            .unwrap();
          let _ = tx.send(());
        });
        let done = rx.recv_timeout(Duration::from_secs(60)).is_ok();
        waited.set(Some(done));
      }
    };
    BEFORE_MEM_BUILD.set(Some(Box::new(hook)));
    let mut n = 0;
    for d in c.scan(None).unwrap() {
      d.unwrap();
      n += 1;
    }
    BEFORE_MEM_BUILD.set(None);
    assert_eq!(waited.get(), Some(true), "the upsert waited for the scan");
    // The scan read its snapshot; the upsert happened.
    assert_eq!(n, 100);
    assert_eq!(c.scan(None).unwrap().count(), 101);
    drop(c);
    drop(db);
    let _ = std::fs::remove_dir_all(&dir);
  }

  #[test]
  fn cursors_round_trip_through_text() {
    for c in [
      ScanCursor {
        key: SourceKey::Seg(7),
        doc: 3,
        lo: 12,
      },
      ScanCursor {
        key: SourceKey::Mem {
          epoch: u64::MAX,
          id: 2,
        },
        doc: 0,
        lo: 0,
      },
    ] {
      assert_eq!(c.to_string().parse::<ScanCursor>().unwrap(), c);
    }
    for bad in [
      "",
      "1",
      "2.s.1.2.3",
      "1.s.1.2",
      "1.s.1.2.3.4",
      "1.x.1.2.3",
      "1.s.-1.2.3",
      "1.m.zz.1.2.3",
      "1.s.1.4294967296.3",
    ] {
      assert!(
        matches!(bad.parse::<ScanCursor>(), Err(Error::InvalidArgument(_))),
        "{bad:?}"
      );
    }
  }
}
