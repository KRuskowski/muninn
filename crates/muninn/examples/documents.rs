// Documents: numeric and string ids, replacing, fetching and deleting.
//
//   cargo run -p muninn-db --example documents
//
// The user guide (book/) shows parts of this file.

use muninn::{Database, Document, Id, Options, Schema};
use serde_json::json;

fn main() -> muninn::Result<()> {
  let db = Database::open("documents-data", Options::default())?;
  // ANCHOR: create
  // Start from an empty collection on every run.
  if db.list_collections()?.iter().any(|name| name == "notes") {
    db.drop_collection("notes")?;
  }
  // A text-only collection: its documents have no vector.
  let notes = db.create_collection("notes", Schema::text(["body"]))?;
  // ANCHOR_END: create

  // ANCHOR: ids
  notes.upsert(&[
    Document::new(7u64).text("body", "a document with a numeric id"),
    Document::new("7").text("body", "a document with a string id"),
    Document::new("note-42")
      .text("body", "first version")
      .payload(json!({"rev": 1})),
  ])?;
  // 7 and "7" are two different documents.
  assert_eq!(notes.stats()?.live_docs, 3);
  // ANCHOR_END: ids

  // ANCHOR: replace
  // Writing an existing id replaces the whole document.
  notes.upsert(&[Document::new("note-42")
    .text("body", "second version")
    .payload(json!({"rev": 2}))])?;
  let doc = notes.get(&Id::from("note-42"))?.expect("note-42 exists");
  assert_eq!(doc.text["body"], "second version");
  assert_eq!(doc.payload, json!({"rev": 2}));
  // ANCHOR_END: replace

  // ANCHOR: delete
  // Unknown ids are ignored; delete_counted says how many existed.
  let deleted = notes.delete_counted(&[Id::from(7u64), Id::from("nope")])?;
  assert_eq!(deleted, 1);
  assert!(notes.get(&Id::from(7u64))?.is_none());
  assert!(notes.get(&Id::from("7"))?.is_some());
  // ANCHOR_END: delete

  println!("{} documents left", notes.stats()?.live_docs);
  Ok(())
}
