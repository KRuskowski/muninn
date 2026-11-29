//! Combined write batches, scans, field boosts and fusion of separate
//! searches (`Fusion::fuse`).

mod common;

use common::TestDir;
use muninn::{
  Database, Document, FieldSpec, Filter, Fusion, Id, Metric, Options, Query,
  Schema, SearchHit, VectorField,
};
use serde_json::json;

fn notes() -> Schema {
  Schema::text(["name", "body"]).filterable(FieldSpec::keyword("t"))
}

/// Every document a scan returns.
fn scan(c: &muninn::Collection, f: Option<&Filter>) -> Vec<Document> {
  c.scan(f)
    .unwrap()
    .collect::<muninn::Result<Vec<_>>>()
    .unwrap()
}

fn ids(docs: &[Document]) -> Vec<Id> {
  docs.iter().map(|d| d.id.clone()).collect()
}

fn note(id: &str, t: &str, body: &str) -> Document {
  Document::new(id)
    .text("body", body)
    .payload(json!({ "t": t }))
}

#[test]
fn a_write_deletes_and_upserts_atomically_and_survives_reopen() {
  let dir = TestDir::new("write");
  {
    let db = Database::open(dir.path(), Options::default()).unwrap();
    let c = db.create_collection("c", notes()).unwrap();
    c.upsert(&[note("a", "fact", "alpha"), note("b", "fact", "beta")])
      .unwrap();
    // Deletes come first: "a" is deleted and written again, "b" goes.
    c.write(
      &[note("a", "fact", "alpha two"), note("c", "edge", "gamma")],
      &[Id::from("a"), Id::from("b"), Id::from("nope")],
    )
    .unwrap();
    let all = scan(&c, None);
    assert_eq!(ids(&all), [Id::from("a"), Id::from("c")]);
    assert_eq!(all[0].text["body"], "alpha two");
    // Empty parts are fine.
    c.write(&[], &[]).unwrap();
    c.write(&[note("d", "fact", "delta")], &[]).unwrap();
    c.write(&[], &[Id::from("d")]).unwrap();
    // A bad document refuses the whole batch, deletes included.
    let bad = Document::new("e").text("nope", "x");
    assert!(c.write(&[bad], &[Id::from("a")]).is_err());
    assert_eq!(scan(&c, None).len(), 2);
  }
  // Replayed from the log.
  let db = Database::open(dir.path(), Options::default()).unwrap();
  let c = db.collection("c").unwrap();
  assert_eq!(ids(&scan(&c, None)), [Id::from("a"), Id::from("c")]);
  let hits = c.search(&Query::text("beta alpha")).unwrap();
  assert_eq!(hits.len(), 1);
  assert_eq!(hits[0].id, Id::from("a"));
  // And from segments.
  c.flush().unwrap();
  drop(c);
  drop(db);
  let db = Database::open(dir.path(), Options::default()).unwrap();
  let c = db.collection("c").unwrap();
  assert_eq!(ids(&scan(&c, None)), [Id::from("a"), Id::from("c")]);
}

#[test]
fn a_torn_write_is_all_or_nothing() {
  let dir = TestDir::new("write-torn");
  let wal = dir.path().join("collections/c/wal");
  {
    let db = Database::open(dir.path(), Options::default()).unwrap();
    let c = db.create_collection("c", notes()).unwrap();
    c.upsert(&[note("a", "fact", "alpha")]).unwrap();
    c.write(&[note("b", "fact", "beta")], &[Id::from("a")])
      .unwrap();
  }
  // Cut the last record (the combined write) short, as a crash would.
  let seg = std::fs::read_dir(&wal)
    .unwrap()
    .map(|e| e.unwrap().path())
    .max()
    .unwrap();
  let len = std::fs::metadata(&seg).unwrap().len();
  let f = std::fs::OpenOptions::new().write(true).open(&seg).unwrap();
  f.set_len(len - 3).unwrap();
  drop(f);
  let db = Database::open(dir.path(), Options::default()).unwrap();
  let c = db.collection("c").unwrap();
  assert_eq!(ids(&scan(&c, None)), [Id::from("a")]);
}

#[test]
fn scan_lists_live_documents_in_write_order_with_filters() {
  let dir = TestDir::new("scan");
  let db = Database::open(
    dir.path(),
    Options::default().memtable_max_docs(3).auto_compact(false),
  )
  .unwrap();
  let c = db.create_collection("c", notes()).unwrap();
  for i in 0..10 {
    let t = if i % 2 == 0 { "fact" } else { "edge" };
    c.upsert(&[note(&format!("n{i}"), t, "x")]).unwrap();
  }
  c.flush().unwrap();
  // Replaced and deleted documents, in segments and in memory.
  c.upsert(&[note("n2", "fact", "replaced")]).unwrap();
  c.delete(&[Id::from("n4"), Id::from("n5")]).unwrap();
  let all = scan(&c, None);
  let names: Vec<String> = all
    .iter()
    .map(|d| match &d.id {
      Id::Str(s) => s.clone(),
      _ => unreachable!(),
    })
    .collect();
  assert_eq!(names, ["n0", "n1", "n3", "n6", "n7", "n8", "n9", "n2"]);
  assert_eq!(all.last().unwrap().text["body"], "replaced");
  assert_eq!(all[0].payload, json!({"t": "fact"}));
  let facts = scan(&c, Some(&Filter::eq("t", "fact")));
  assert_eq!(facts.len(), 4);
  assert!(c.scan(Some(&Filter::eq("undeclared", "x"))).is_err());
}

#[test]
fn boosts_weigh_fields_before_the_best_one_is_chosen() {
  let dir = TestDir::new("boost");
  let db = Database::open(dir.path(), Options::default()).unwrap();
  let c = db.create_collection("c", notes()).unwrap();
  c.upsert(&[
    Document::new("in-body")
      .text("name", "kernel notes")
      .text("body", "landlock"),
    Document::new("in-name")
      .text("name", "landlock rules for the kernel sandbox")
      .text("body", "kernel"),
  ])
  .unwrap();
  let top = |q: Query| c.search(&q).unwrap()[0].id.clone();
  // Unboosted, the short body wins.
  assert_eq!(top(Query::text("landlock")), Id::from("in-body"));
  assert_eq!(
    top(Query::text("landlock").boost("name", 4.0)),
    Id::from("in-name")
  );
  let plain = c.search(&Query::text("landlock").fields(["name"])).unwrap();
  let boosted = c
    .search(&Query::text("landlock").fields(["name"]).boost("name", 2.0))
    .unwrap();
  assert!((boosted[0].score - 2.0 * plain[0].score).abs() < 1e-4);
  // Bad boosts are refused whatever else the query asks. Before, they
  // were only checked when the query had text, huge weights were taken
  // (scores near f32::MAX, infinite after weighted fusion) and a boost
  // of a field the query did not search was silently ignored.
  let bad = |q: Query| {
    let e = c.search(&q).unwrap_err();
    assert!(matches!(e, muninn::Error::InvalidArgument(_)), "{e:?}");
    e.to_string()
  };
  bad(Query::text("x").boost("nope", 2.0));
  for w in [
    0.0,
    -1.0,
    f32::NAN,
    f32::INFINITY,
    3e38,
    Query::MAX_BOOST * 2.0,
  ] {
    assert!(bad(Query::text("x").boost("name", w)).contains("at most"));
  }
  assert!(
    c.search(&Query::text("x").boost("name", Query::MAX_BOOST))
      .is_ok()
  );
  let msg = bad(Query::text("x").fields(["body"]).boost("name", 2.0));
  assert!(msg.contains("does not search"), "{msg}");
}

#[test]
fn boosts_need_a_text_query() {
  let dir = TestDir::new("boost-vector");
  let db = Database::open(dir.path(), Options::default()).unwrap();
  let c = db
    .create_collection(
      "c",
      Schema::vector(VectorField::flat(2, Metric::L2)).text_fields(["body"]),
    )
    .unwrap();
  c.upsert(&[Document::new(1u64).vector(vec![1.0, 0.0]).text("body", "x")])
    .unwrap();
  for q in [
    Query::vector(vec![1.0, 0.0]).boost("nope", f32::NAN),
    Query::vector(vec![1.0, 0.0]).boost("body", 2.0),
  ] {
    assert!(
      matches!(c.search(&q), Err(muninn::Error::InvalidArgument(_))),
      "{q:?}"
    );
  }
  assert!(
    c.search(&Query::hybrid(vec![1.0, 0.0], "x").boost("body", 2.0))
      .is_ok()
  );
}

#[test]
fn fuse_combines_separate_searches_like_a_hybrid_query() {
  let dir = TestDir::new("fuse");
  let db = Database::open(dir.path(), Options::default()).unwrap();
  let c = db
    .create_collection(
      "c",
      Schema::vector(VectorField::flat(2, Metric::Cosine))
        .text_fields(["body"]),
    )
    .unwrap();
  let docs: Vec<Document> = (0..20u64)
    .map(|i| {
      let a = i as f32 / 20.0;
      Document::new(i)
        .vector(vec![a.cos(), a.sin()])
        .text("body", if i % 3 == 0 { "red fox" } else { "blue fox" })
        .payload(json!(i))
    })
    .collect();
  c.upsert(&docs).unwrap();
  let v = vec![1.0, 0.2];
  for fusion in [
    Fusion::Rrf { k: 60 },
    Fusion::Weighted {
      vector: 0.7,
      text: 0.3,
    },
  ] {
    let k = 5;
    let side = Query::hybrid_candidates(k);
    assert_eq!(side, 40);
    let want = c
      .search(&Query::hybrid(v.clone(), "red fox").k(k).fusion(fusion))
      .unwrap();
    let vh = c.search(&Query::vector(v.clone()).k(side)).unwrap();
    let th = c.search(&Query::text("red fox").k(side)).unwrap();
    let got = fusion.fuse(&vh, &th, k);
    let key = |h: &[SearchHit]| -> Vec<(Id, Option<f32>, Option<f32>)> {
      h.iter()
        .map(|h| (h.id.clone(), h.vector_score, h.text_score))
        .collect()
    };
    assert_eq!(key(&got), key(&want), "{fusion:?}");
    for (g, w) in got.iter().zip(&want) {
      assert!((g.score - w.score).abs() < 1e-6);
    }
  }
  // Payloads come along; repeats in one list count once.
  let a = SearchHit::new(1u64, 0.9).payload(json!("one"));
  let b = SearchHit::new(2u64, 0.8);
  let fused = Fusion::Rrf { k: 60 }.fuse(
    &[a.clone(), b.clone(), a.clone()],
    &[b.clone(), a.clone()],
    10,
  );
  assert_eq!(fused.len(), 2);
  assert_eq!(fused[0].id, Id::from(1u64));
  assert_eq!(fused[0].payload, Some(json!("one")));
  assert_eq!(fused[1].vector_score, Some(0.8));
  assert!(Fusion::default().fuse(&[], &[], 3).is_empty());
}

/// Equal fused scores come in the order documents first appear, the
/// vector list read before the text list: the same every time, whatever
/// the hash order of ids.
#[test]
fn fuse_breaks_ties_by_first_appearance() {
  let h = |id: u64, s: f32| SearchHit::new(id, s);
  let ids =
    |v: Vec<SearchHit>| -> Vec<Id> { v.into_iter().map(|h| h.id).collect() };
  let rrf = Fusion::Rrf { k: 60 };
  // Rank 1 on one side each: equal RRF scores.
  for _ in 0..20 {
    assert_eq!(
      ids(rrf.fuse(&[h(5, 0.9)], &[h(3, 7.0)], 2)),
      [5u64, 3].map(Id::from)
    );
    assert_eq!(
      ids(rrf.fuse(&[h(3, 0.9)], &[h(5, 7.0)], 2)),
      [3u64, 5].map(Id::from)
    );
  }
  // Weighted: a and c normalise to 0.5, b and d to 0.
  let w = Fusion::Weighted {
    vector: 0.5,
    text: 0.5,
  };
  let got = w.fuse(&[h(10, 1.0), h(11, 0.5)], &[h(12, 2.0), h(13, 1.0)], 4);
  assert_eq!(ids(got.clone()), [10u64, 12, 11, 13].map(Id::from));
  assert_eq!(got[0].score, got[1].score);
  assert_eq!(got[2].score, got[3].score);
  // The order of the first list decides between ids seen in both.
  let got = rrf.fuse(&[h(1, 0.9), h(2, 0.8)], &[h(2, 9.0), h(1, 8.0)], 2);
  assert_eq!(ids(got), [1u64, 2].map(Id::from));
}
