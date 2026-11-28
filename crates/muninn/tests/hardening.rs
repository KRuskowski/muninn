//! Regression tests from the 1.0 hardening work (fuzzing, soak, review).
//! Each was seen to fail before its fix.

mod common;

use std::path::Path;

use common::{TestDir, files_with_prefix};
use muninn::store::{Durability as WalDurability, Wal, WalOptions};
use muninn::{
  Database, Document, Durability, Id, Metric, Options, Schema, VectorField,
};
use serde_json::json;

const DIM: usize = 4;

fn schema() -> Schema {
  Schema::vector(VectorField::flat(DIM, Metric::L2)).with_text_fields(["t"])
}

fn doc(id: u64) -> Document {
  Document::new(id)
    .vector(vec![id as f32, 1.0, 2.0, 3.0])
    .text("t", format!("doc {id}"))
    .payload(json!({"id": id}))
}

fn opts() -> Options {
  Options {
    durability: Durability::SyncEachWrite,
    auto_compact: false,
    ..Options::default()
  }
}

fn wal_dir(db: &Path) -> std::path::PathBuf {
  db.join("collections").join("c").join("wal")
}

/// A log cut by damage at or below the manifest's checkpoint was accepted
/// silently, dropping acknowledged writes that followed the damage in the
/// same log file. Recovery reported the log's end after skipping ahead to
/// the checkpoint, so "the log ends below the checkpoint" never held.
///
/// The log is rebuilt the way a flush racing writes leaves it: one file
/// holding records up to the checkpoint and the acknowledged records
/// after it (writes that arrived between freezing the memtable and
/// rotating the log). Then a record below the checkpoint is damaged.
#[test]
fn log_damaged_below_the_checkpoint_refuses_to_open() {
  let dir = TestDir::new("wal-below-checkpoint");
  let cp;
  {
    let db = Database::open(dir.path(), opts()).unwrap();
    let c = db.create_collection("c", schema()).unwrap();
    for i in 0..20 {
      c.upsert(&[doc(i)]).unwrap();
    }
    c.flush().unwrap();
    cp = c.stats().unwrap().checkpoint_lsn;
    assert_eq!(cp, 20);
    for i in 100..110 {
      c.upsert(&[doc(i)]).unwrap();
    }
  }
  // The acknowledged records after the checkpoint, as logged.
  let wal = wal_dir(dir.path());
  let mut tail = Vec::new();
  {
    let w = Wal::open(&wal, WalOptions::default()).unwrap();
    w.replay(cp + 1, |lsn, p| {
      tail.push((lsn, p.to_vec()));
      Ok(())
    })
    .unwrap();
    w.close().unwrap();
  }
  assert_eq!(tail.len(), 10);
  // One file: 20 checkpointed records (never replayed, so any bytes),
  // then the tail with its original LSNs.
  std::fs::remove_dir_all(&wal).unwrap();
  const FILLER: &[u8] = b"checkpointed";
  {
    let o = WalOptions {
      durability: WalDurability::NoSync,
      ..WalOptions::default()
    };
    let w = Wal::open(&wal, o).unwrap();
    for _ in 0..cp {
      w.append(FILLER).unwrap();
    }
    for (lsn, p) in &tail {
      assert_eq!(w.append(p).unwrap(), *lsn);
    }
    w.close().unwrap();
  }
  {
    let db = Database::open(dir.path(), opts()).unwrap();
    let c = db.collection("c").unwrap();
    assert!(c.get(&Id::U64(105)).unwrap().is_some(), "log rebuilt wrong");
  }
  // Damage record 5, well below the checkpoint.
  let segs = files_with_prefix(&wal, "0");
  assert_eq!(segs.len(), 1, "{segs:?}");
  let mut bytes = std::fs::read(&segs[0]).unwrap();
  let at = 32 + 4 * (8 + FILLER.len()) + 8 + 3;
  bytes[at] ^= 0xff;
  std::fs::write(&segs[0], bytes).unwrap();
  for _ in 0..2 {
    let db = Database::open(dir.path(), opts()).unwrap();
    if let Ok(c) = db.collection("c") {
      let lost = c.get(&Id::U64(105)).unwrap().is_none();
      panic!("damaged log accepted; acknowledged writes lost: {lost}");
    }
    let failures = db.open_failures();
    assert!(
      failures[0].1.contains("damaged before its end"),
      "{failures:?}"
    );
  }
}
