// Durability and storage: choosing when writes are on disk, what a
// collection looks like after writes, flushes and compaction, and
// reopening a database.
//
//   cargo run -p muninn-db --example durability
//
// The user guide (book/) shows parts of this file.

use std::time::Duration;

use muninn::{Database, Document, Durability, Options, Schema};

fn main() -> muninn::Result<()> {
  // ANCHOR: modes
  // Confirmed once on disk (the default, safest):
  let safest = Options::default();
  // On disk at most 10 ms after confirming (much faster for small
  // writes; a power cut loses at most the last 10 ms):
  let batched = Options::default().sync_every(Duration::from_millis(10));
  // Left to the operating system (survives the program crashing, not
  // the machine):
  let fastest = Options::default().durability(Durability::NoSync);
  // ANCHOR_END: modes
  let _ = (safest, fastest);

  // ANCHOR: lifecycle
  {
    let db = Database::open("durability-data", batched.clone())?;
    if db.list_collections()?.iter().any(|name| name == "events") {
      db.drop_collection("events")?;
    }
    let events = db.create_collection("events", Schema::text(["msg"]))?;
    for i in 0..3u64 {
      events.upsert(&[Document::new(i).text("msg", format!("event {i}"))])?;
    }
    events.delete(&[0u64.into()])?;
    // Recent writes are held in memory (and in the write-ahead log).
    let s = events.stats()?;
    println!(
      "written:   {} live, {} in memory, {} segments",
      s.live_docs,
      s.memtable_docs,
      s.segments.len()
    );
    // flush() writes them to an on-disk segment.
    events.flush()?;
    let s = events.stats()?;
    println!(
      "flushed:   {} live, {} in memory, {} segments",
      s.live_docs,
      s.memtable_docs,
      s.segments.len()
    );
    events.upsert(&[Document::new(9u64).text("msg", "a late event")])?;
    events.flush()?;
    // compact() merges all segments into one and drops deleted
    // documents for good.
    events.compact()?;
    let s = events.stats()?;
    println!(
      "compacted: {} live, {} deleted, {} segment(s)",
      s.live_docs,
      s.deleted_docs,
      s.segments.len()
    );
  } // Dropping the database and its collections closes them.

  // Reopening finds every confirmed write.
  let db = Database::open("durability-data", batched)?;
  let events = db.collection("events")?;
  println!("reopened:  {} live", events.stats()?.live_docs);
  // ANCHOR_END: lifecycle
  assert_eq!(events.stats()?.live_docs, 3);
  Ok(())
}
