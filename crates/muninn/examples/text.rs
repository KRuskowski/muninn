// Text analysis: how words are matched, and what the English analyzer
// changes compared with the default one.
//
//   cargo run -p muninn-db --example text
//
// The user guide (book/) shows parts of this file.

use muninn::{
  AnalyzerConfig, Collection, Database, Document, Options, Query, Schema,
};

/// How many documents a keyword search finds.
fn found(c: &Collection, words: &str) -> muninn::Result<usize> {
  Ok(c.search(&Query::text(words))?.len())
}

fn main() -> muninn::Result<()> {
  let db = Database::open("text-data", Options::default())?;
  for name in db.list_collections()? {
    db.drop_collection(&name)?;
  }
  // ANCHOR: analyzers
  // The default analyzer only lowercases. The English one also folds
  // accents, skips common words and reduces words to their stem.
  let plain = db.create_collection("plain", Schema::text(["body"]))?;
  let english = db.create_collection(
    "english",
    Schema::text(["body"]).with_analyzer(AnalyzerConfig::english()),
  )?;
  // Or pick the parts you want:
  let folded = db.create_collection(
    "folded",
    Schema::text(["body"]).with_analyzer(AnalyzerConfig {
      fold_diacritics: true,
      ..AnalyzerConfig::default()
    }),
  )?;
  // ANCHOR_END: analyzers
  for c in [&plain, &english, &folded] {
    c.upsert(&[
      Document::new(1u64).text("body", "The runner was running in the Café"),
      Document::new(2u64).text("body", "Ünïcödé text: ДОБРЫЙ день"),
    ])?;
  }

  // ANCHOR: matching
  // Upper and lower case never matter, in any script.
  assert_eq!(found(&plain, "CAFÉ")?, 1);
  assert_eq!(found(&plain, "добрый")?, 1);
  // Accents matter unless they are folded.
  assert_eq!(found(&plain, "cafe")?, 0);
  assert_eq!(found(&folded, "cafe")?, 1);
  assert_eq!(found(&english, "unicode")?, 1);
  // Stemming: "runs" and "running" both become "run".
  assert_eq!(found(&plain, "runs")?, 0);
  assert_eq!(found(&english, "runs")?, 1);
  // Stop words are skipped: a query of only "the" finds nothing.
  assert_eq!(found(&plain, "the")?, 1);
  assert_eq!(found(&english, "the")?, 0);
  // ANCHOR_END: matching
  println!("all text matches as expected");
  Ok(())
}
