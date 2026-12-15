//! The embedder on the tiny test model (`tests/data/tiny`, written by
//! `scripts/tiny-onnx-model.py`) against the PyTorch reference recorded
//! with it: token ids, both poolings, truncation, batches, threads, and
//! the refusal of files other than the expected ones. Needs no network;
//! needs ONNX Runtime (`ORT_DYLIB_PATH`, see
//! `scripts/fetch-onnxruntime.py`).

use std::path::PathBuf;

use muninn_core::Error;
use muninn_embed::testing::{TINY_DIM, tiny_model_dir, write_tiny_model};
use muninn_embed::{Embedder, ModelHashes, ModelSettings, Pooling};
use serde_json::Value;

fn reference() -> Value {
  let p = tiny_model_dir().join("reference.json");
  serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()
}

fn temp(name: &str) -> PathBuf {
  let d = std::env::temp_dir()
    .join(format!("muninn-embed-{name}-{}", std::process::id()));
  let _ = std::fs::remove_dir_all(&d);
  d
}

fn texts(r: &Value) -> Vec<String> {
  r["texts"]
    .as_array()
    .unwrap()
    .iter()
    .map(|t| t.as_str().unwrap().to_string())
    .collect()
}

fn floats(v: &Value) -> Vec<f32> {
  v.as_array()
    .unwrap()
    .iter()
    .map(|x| x.as_f64().unwrap() as f32)
    .collect()
}

fn settings(pool: Pooling) -> ModelSettings {
  ModelSettings::new(pool).max_tokens(64)
}

fn check(pool: Pooling, key: &str, threads: usize) -> Vec<Vec<f32>> {
  let r = reference();
  let texts = texts(&r);
  let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
  let e = Embedder::open(&tiny_model_dir(), &settings(pool), threads).unwrap();
  assert_eq!(e.dim(), TINY_DIM);
  let got = e.embed(&refs).unwrap();
  for (i, t) in refs.iter().enumerate() {
    let ids: Vec<u32> = r["token_ids"][i]
      .as_array()
      .unwrap()
      .iter()
      .map(|x| x.as_u64().unwrap() as u32)
      .collect();
    assert_eq!(e.token_ids(t).unwrap(), ids, "token ids of {t:?}");
    let want = floats(&r[key][i]);
    for (g, w) in got[i].iter().zip(&want) {
      assert!((g - w).abs() < 1e-5, "{key} {t:?}: {g} vs {w}");
    }
  }
  got
}

#[test]
fn cls_pooling_matches_the_reference() {
  check(Pooling::Cls, "cls", 2);
}

#[test]
fn mean_pooling_matches_the_reference() {
  check(Pooling::Mean, "mean", 2);
}

/// The same vectors, bit for bit, with any number of threads.
#[test]
fn thread_count_does_not_change_vectors() {
  let one = check(Pooling::Mean, "mean", 1);
  for t in [2, 3, 8] {
    assert_eq!(check(Pooling::Mean, "mean", t), one, "{t} threads");
  }
}

/// A text embedded alone or padded in a batch with longer ones gets
/// (nearly) the same vector: padding is masked out.
#[test]
fn padding_does_not_change_vectors() {
  let r = reference();
  let texts = texts(&r);
  let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
  let e =
    Embedder::open(&tiny_model_dir(), &settings(Pooling::Cls), 2).unwrap();
  let batch = e.embed(&refs).unwrap();
  for (i, t) in refs.iter().enumerate() {
    let alone = &e.embed(&[t]).unwrap()[0];
    let cos: f32 = alone.iter().zip(&batch[i]).map(|(a, b)| a * b).sum();
    assert!(cos > 0.999_999, "{t:?}: cosine {cos}");
  }
  assert!(e.embed(&[]).unwrap().is_empty());
  // Many texts: several runs, results in input order.
  let many: Vec<String> =
    (0..100).map(|i| "the cat ".repeat(i % 20 + 1)).collect();
  let m: Vec<&str> = many.iter().map(String::as_str).collect();
  let all = e.embed(&m).unwrap();
  for i in [0, 19, 20, 99] {
    let alone = &e.embed(&[m[i]]).unwrap()[0];
    let cos: f32 = alone.iter().zip(&all[i]).map(|(a, b)| a * b).sum();
    assert!(cos > 0.999_999, "text {i}");
  }
}

#[test]
fn texts_are_cut_at_max_tokens() {
  let e = Embedder::open(
    &tiny_model_dir(),
    &ModelSettings::new(Pooling::Cls).max_tokens(5),
    1,
  )
  .unwrap();
  let ids = e.token_ids("the cat the dog the cat").unwrap();
  assert_eq!(ids.len(), 5);
  assert_eq!((ids[0], ids[4]), (2, 3), "[CLS] ... [SEP]");
  let err = Embedder::open(
    &tiny_model_dir(),
    &settings(Pooling::Cls).max_tokens(65),
    1,
  )
  .unwrap_err();
  assert!(err.to_string().contains("max_tokens"), "{err}");
}

#[test]
fn prefixes_are_put_in_front() {
  let s = settings(Pooling::Cls)
    .query_prefix("search: ")
    .document_prefix("note: ");
  let e = Embedder::open(&tiny_model_dir(), &s, 1).unwrap();
  assert_eq!(
    e.embed_query("cat").unwrap(),
    e.embed(&["search: cat"]).unwrap()[0]
  );
  assert_eq!(
    e.embed_documents(&["cat"]).unwrap(),
    e.embed(&["note: cat"]).unwrap()
  );
}

/// Each of the three files is checked against its expected hash before
/// it is used; a mismatch is `Unavailable` and names the file.
#[test]
fn other_files_are_refused() {
  let dir = temp("hashes");
  write_tiny_model(&dir).unwrap();
  let s = settings(Pooling::Cls);
  let e = Embedder::open(&dir, &s, 1).unwrap();
  let want = e.hashes().clone();
  assert_eq!(
    want.model,
    muninn_embed::sha256_file(&dir.join("model.onnx")).unwrap()
  );
  Embedder::open_verified(&dir, &s, 1, &want).unwrap();
  for file in ["model.onnx", "tokenizer.json", "config.json"] {
    write_tiny_model(&dir).unwrap();
    let mut bytes = std::fs::read(dir.join(file)).unwrap();
    bytes.push(b' ');
    std::fs::write(dir.join(file), bytes).unwrap();
    match Embedder::open_verified(&dir, &s, 1, &want).unwrap_err() {
      Error::Unavailable(m) => {
        assert!(m.contains(file) && m.contains("refusing"), "{m}")
      }
      e => panic!("{file}: {e}"),
    }
  }
  // Missing files.
  write_tiny_model(&dir).unwrap();
  std::fs::remove_file(dir.join("tokenizer.json")).unwrap();
  assert!(matches!(
    Embedder::open(&dir, &s, 1),
    Err(Error::NotFound(_))
  ));
  // Not an ONNX model.
  write_tiny_model(&dir).unwrap();
  std::fs::write(dir.join("model.onnx"), b"not a model").unwrap();
  assert!(matches!(
    Embedder::open(&dir, &s, 1),
    Err(Error::InvalidArgument(_))
  ));
  let none = ModelHashes::default();
  assert!(Embedder::open_verified(&tiny_model_dir(), &s, 1, &none).is_err());
  std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn hashes_are_the_files() {
  assert_eq!(
    muninn_embed::sha256_hex(b"abc"),
    "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
  );
  let e =
    Embedder::open(&tiny_model_dir(), &settings(Pooling::Cls), 1).unwrap();
  for (file, h) in e.hashes().files() {
    assert_eq!(
      h,
      muninn_embed::sha256_file(&tiny_model_dir().join(file)).unwrap()
    );
  }
  assert!(muninn_embed::onnxruntime_version().unwrap().contains("ORT"));
}
