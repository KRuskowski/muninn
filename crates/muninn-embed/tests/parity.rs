//! muninn's token ids and vectors against the reference implementations:
//! the float32 models against Hugging Face `transformers` and
//! `sentence-transformers` (`tests/data/reference.json`, from
//! `scripts/embed-reference.py`), the int8 model against fastembed 0.9.1
//! (`tests/data/reference-fastembed.json`, from
//! `scripts/embed-reference-fastembed.py`).
//!
//! These tests need the real model weights. They run when
//! `MUNINN_TEST_MODELS` names a directory holding the models (for
//! example after `muninn model fetch bge-small-en-v1.5 --models DIR`),
//! and are skipped with a message otherwise; each model missing from
//! the directory is skipped the same way.

use std::path::PathBuf;

use muninn_embed::{Embedder, known_model};
use serde_json::Value;

fn reference() -> Value {
  let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/reference.json");
  serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// The models directory, or `None` (with a message) to skip.
fn models() -> Option<PathBuf> {
  match std::env::var_os("MUNINN_TEST_MODELS") {
    Some(d) if !d.is_empty() => Some(PathBuf::from(d)),
    _ => {
      eprintln!(
        "skipped: set MUNINN_TEST_MODELS to a directory with the known \
         models to compare them with the reference"
      );
      None
    }
  }
}

fn b64(s: &str) -> Vec<u8> {
  let val = |c: u8| -> u32 {
    match c {
      b'A'..=b'Z' => u32::from(c - b'A'),
      b'a'..=b'z' => u32::from(c - b'a') + 26,
      b'0'..=b'9' => u32::from(c - b'0') + 52,
      b'+' => 62,
      b'/' => 63,
      _ => panic!("bad base64"),
    }
  };
  let s: Vec<u8> = s.bytes().filter(|&c| c != b'=').collect();
  let mut out = Vec::new();
  for chunk in s.chunks(4) {
    let mut n = 0u32;
    for (i, &c) in chunk.iter().enumerate() {
      n |= val(c) << (18 - 6 * i);
    }
    let bytes = [(n >> 16) as u8, (n >> 8) as u8, n as u8];
    out.extend_from_slice(&bytes[..chunk.len() - 1]);
  }
  out
}

fn f32s(s: &str) -> Vec<f32> {
  b64(s)
    .chunks_exact(4)
    .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    .collect()
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
  let dot: f64 = a
    .iter()
    .zip(b)
    .map(|(x, y)| f64::from(*x) * f64::from(*y))
    .sum();
  let na: f64 = a.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
  let nb: f64 = b.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
  dot / (na * nb)
}

/// Each known model present: open it, with every file checked.
fn present(dir: &std::path::Path, name: &str) -> Option<Embedder> {
  if !dir.join(name).join(muninn_embed::MODEL_FILE).exists() {
    eprintln!("skipped {name}: not in {}", dir.display());
    return None;
  }
  Some(Embedder::open_known(dir, name, 4).unwrap())
}

#[test]
fn token_ids_equal_the_reference() {
  let Some(dir) = models() else { return };
  let r = reference();
  let texts: Vec<&str> = r["texts"]
    .as_array()
    .unwrap()
    .iter()
    .map(|t| t.as_str().unwrap())
    .collect();
  for (name, m) in r["models"].as_object().unwrap() {
    let Some(e) = present(&dir, name) else {
      continue;
    };
    for (i, t) in texts.iter().enumerate() {
      let want: Vec<u32> = m["token_ids"][i]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as u32)
        .collect();
      assert_eq!(e.token_ids(t).unwrap(), want, "{name}, text {i}: {t:?}");
    }
    eprintln!("{name}: token ids of {} texts equal", texts.len());
  }
}

#[test]
fn vectors_match_the_reference() {
  let Some(dir) = models() else { return };
  let r = reference();
  let texts: Vec<&str> = r["texts"]
    .as_array()
    .unwrap()
    .iter()
    .map(|t| t.as_str().unwrap())
    .collect();
  for (name, m) in r["models"].as_object().unwrap() {
    let Some(e) = present(&dir, name) else {
      continue;
    };
    assert_eq!(e.dim(), m["dim"].as_u64().unwrap() as usize);
    let got = e.embed(&texts).unwrap();
    let mut min = f64::MAX;
    for (i, v) in got.iter().enumerate() {
      let want = f32s(m["vectors"][i].as_str().unwrap());
      let c = cosine(v, &want);
      assert!(c >= 0.999, "{name}, text {i} ({:?}): cosine {c}", texts[i]);
      min = min.min(c);
    }
    eprintln!("{name}: {} vectors, min cosine {min:.7}", texts.len());
  }
}

/// A call gets the same vectors, bit for bit, with any number of
/// threads. A text embedded alone or among others may differ in the
/// last bits (the matrix products have other shapes), not more.
#[test]
fn vectors_do_not_depend_on_threads_or_batch() {
  let Some(dir) = models() else { return };
  let name = "bge-small-en-v1.5";
  let r = reference();
  let texts: Vec<&str> = r["texts"]
    .as_array()
    .unwrap()
    .iter()
    .map(|t| t.as_str().unwrap())
    .collect();
  let Some(four) = present(&dir, name) else {
    return;
  };
  let m = known_model(name).unwrap();
  let one = Embedder::open(&dir.join(name), &m.settings(), 1).unwrap();
  let all4 = four.embed(&texts).unwrap();
  let all1 = one.embed(&texts).unwrap();
  assert_eq!(all4, all1, "1 vs 4 threads");
  for (i, t) in texts.iter().enumerate() {
    let alone = &one.embed(&[t]).unwrap()[0];
    assert!(cosine(alone, &all1[i]) > 0.999_999, "alone vs batch: {i}");
  }
  // Query and document of the same text differ only by the prefix.
  let q = four.embed_query("hello world").unwrap();
  let d = four
    .embed(&[&format!("{}hello world", m.query_prefix)])
    .unwrap();
  assert_eq!(q, d[0]);
  // The same call on the same embedder again.
  assert_eq!(four.embed(&texts).unwrap(), all4);
}

/// The int8 model gives fastembed's vectors: the same ONNX Runtime
/// version, tokenisation, padding and numpy's normalisation.
#[test]
fn int8_vectors_match_fastembed() {
  let Some(dir) = models() else { return };
  let name = "bge-small-en-v1.5-int8";
  let Some(e) = present(&dir, name) else { return };
  let r = reference();
  let texts: Vec<&str> = r["texts"]
    .as_array()
    .unwrap()
    .iter()
    .map(|t| t.as_str().unwrap())
    .collect();
  let path = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/data/reference-fastembed.json"
  );
  let fe: Value =
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
  assert_eq!(fe["model"], name);
  let got = e.embed(&texts).unwrap();
  let mut min = f64::MAX;
  let mut identical = 0;
  for (i, v) in got.iter().enumerate() {
    let want = f32s(fe["vectors"][i].as_str().unwrap());
    let c = cosine(v, &want);
    assert!(c >= 0.999, "text {i} ({:?}): cosine {c}", texts[i]);
    min = min.min(c);
    identical += usize::from(*v == want);
  }
  eprintln!(
    "{name} vs fastembed {}: min cosine {min:.9}, {identical} of {} \
     bit-identical",
    fe["versions"]["fastembed"],
    texts.len()
  );
}
