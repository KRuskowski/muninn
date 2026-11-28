// Backups: an online backup while the database is open, checking it,
// and restoring it into a new directory.
//
//   cargo run -p muninn-db --example backup
//
// The user guide (book/) shows parts of this file.

use muninn::{BackupOptions, Database, Document, Options, Schema};

fn main() -> muninn::Result<()> {
  for dir in ["backup-data", "backup-copy", "backup-restored"] {
    let _ = std::fs::remove_dir_all(dir);
  }
  let db = Database::open("backup-data", Options::default())?;
  let notes = db.create_collection("notes", Schema::text(["body"]))?;
  notes.upsert(&[
    Document::new(1u64).text("body", "first note"),
    Document::new(2u64).text("body", "second note"),
  ])?;

  // ANCHOR: backup
  // While the database keeps serving reads and writes:
  let report = db.backup_to("backup-copy")?;
  for c in &report.collections {
    println!("{}: up to write {}, {} files", c.name, c.last_lsn, c.files);
  }
  // Only some collections, copying every file instead of hard-linking:
  let opts = BackupOptions::default()
    .copy(true)
    .collections(Some(vec!["notes".into()]));
  let _ = opts;
  // ANCHOR_END: backup

  // ANCHOR: check
  let check = muninn::check("backup-copy")?;
  println!("backup ok: {}", check.is_ok());
  // ANCHOR_END: check

  // ANCHOR: restore
  muninn::restore("backup-copy", "backup-restored")?;
  let restored = Database::open("backup-restored", Options::default())?;
  let n = restored.collection("notes")?.stats()?.live_docs;
  println!("restored: {n} documents");
  // ANCHOR_END: restore
  drop(restored);
  drop(notes);
  drop(db);
  for dir in ["backup-data", "backup-copy", "backup-restored"] {
    let _ = std::fs::remove_dir_all(dir);
  }
  Ok(())
}
