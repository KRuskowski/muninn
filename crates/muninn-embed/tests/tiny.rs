//! The encoder against a plain `f64` implementation of BERT, on tiny
//! random models: every layer, both poolings, the activations, groups of
//! texts, truncation, thread counts. Runs without downloading anything.

use std::path::PathBuf;

use muninn_embed::testing::{Tensors, TinyConfig, write_model};
use muninn_embed::{Embedder, ModelSettings, Pooling};

fn temp(name: &str) -> PathBuf {
  let d = std::env::temp_dir()
    .join(format!("muninn-embed-{name}-{}", std::process::id()));
  let _ = std::fs::remove_dir_all(&d);
  d
}

fn t<'a>(w: &'a Tensors, name: &str) -> &'a [f32] {
  &w[name].1
}

/// `x[rows, n_in] * W^T + b`, W being `[n_out, n_in]`.
fn linear(x: &[f64], rows: usize, w: &[f32], b: &[f32]) -> Vec<f64> {
  let n_out = b.len();
  let n_in = w.len() / n_out;
  let mut y = vec![0f64; rows * n_out];
  for r in 0..rows {
    for o in 0..n_out {
      let mut s = f64::from(b[o]);
      for i in 0..n_in {
        s += x[r * n_in + i] * f64::from(w[o * n_in + i]);
      }
      y[r * n_out + o] = s;
    }
  }
  y
}

fn norm(x: &mut [f64], g: &[f32], b: &[f32]) {
  let h = g.len();
  for row in x.chunks_mut(h) {
    let m = row.iter().sum::<f64>() / h as f64;
    let v = row.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / h as f64;
    for (i, x) in row.iter_mut().enumerate() {
      *x = (*x - m) / (v + 1e-12).sqrt() * f64::from(g[i]) + f64::from(b[i]);
    }
  }
}

fn erf(x: f64) -> f64 {
  // Abramowitz-Stegun would not do here; a series is exact enough.
  if x.abs() > 6.0 {
    return x.signum();
  }
  let mut sum = x;
  let mut term = x;
  let mut n = 0.0;
  while term.abs() > 1e-18 {
    n += 1.0;
    term *= -x * x / n;
    sum += term / (2.0 * n + 1.0);
  }
  2.0 / std::f64::consts::PI.sqrt() * sum
}

/// BERT, written out plainly in `f64`.
fn reference(
  w: &Tensors,
  cfg: &TinyConfig,
  ids: &[u32],
  pool: Pooling,
) -> Vec<f64> {
  let h = cfg.hidden;
  let n = ids.len();
  let mut x = vec![0f64; n * h];
  for (p, &id) in ids.iter().enumerate() {
    for j in 0..h {
      x[p * h + j] =
        f64::from(
          t(w, "embeddings.word_embeddings.weight")[id as usize * h + j],
        ) + f64::from(t(w, "embeddings.position_embeddings.weight")[p * h + j])
          + f64::from(t(w, "embeddings.token_type_embeddings.weight")[j]);
    }
  }
  norm(
    &mut x,
    t(w, "embeddings.LayerNorm.weight"),
    t(w, "embeddings.LayerNorm.bias"),
  );
  let d = h / cfg.heads;
  for l in 0..cfg.layers {
    let p = |s: &str| format!("encoder.layer.{l}.{s}");
    let lin = |x: &[f64], rows, name: &str| {
      linear(
        x,
        rows,
        t(w, &p(&format!("{name}.weight"))),
        t(w, &p(&format!("{name}.bias"))),
      )
    };
    let q = lin(&x, n, "attention.self.query");
    let k = lin(&x, n, "attention.self.key");
    let v = lin(&x, n, "attention.self.value");
    let mut ctx = vec![0f64; n * h];
    for head in 0..cfg.heads {
      for i in 0..n {
        let mut s: Vec<f64> = (0..n)
          .map(|j| {
            (0..d)
              .map(|c| q[i * h + head * d + c] * k[j * h + head * d + c])
              .sum::<f64>()
              / (d as f64).sqrt()
          })
          .collect();
        let m = s.iter().cloned().fold(f64::MIN, f64::max);
        s.iter_mut().for_each(|v| *v = (*v - m).exp());
        let z: f64 = s.iter().sum();
        for c in 0..d {
          ctx[i * h + head * d + c] =
            (0..n).map(|j| s[j] / z * v[j * h + head * d + c]).sum();
        }
      }
    }
    let mut a = lin(&ctx, n, "attention.output.dense");
    a.iter_mut().zip(&x).for_each(|(a, x)| *a += x);
    norm(
      &mut a,
      t(w, &p("attention.output.LayerNorm.weight")),
      t(w, &p("attention.output.LayerNorm.bias")),
    );
    let mut f = lin(&a, n, "intermediate.dense");
    for v in f.iter_mut() {
      *v = match cfg.act {
        "relu" => v.max(0.0),
        "gelu_new" => {
          0.5
            * *v
            * (1.0
              + ((2.0 / std::f64::consts::PI).sqrt()
                * (*v + 0.044715 * v.powi(3)))
              .tanh())
        }
        _ => 0.5 * *v * (1.0 + erf(*v / 2f64.sqrt())),
      };
    }
    let mut y = lin(&f, n, "output.dense");
    y.iter_mut().zip(&a).for_each(|(y, a)| *y += a);
    norm(
      &mut y,
      t(w, &p("output.LayerNorm.weight")),
      t(w, &p("output.LayerNorm.bias")),
    );
    x = y;
  }
  let mut out = match pool {
    Pooling::Cls => x[..h].to_vec(),
    _ => (0..h)
      .map(|j| (0..n).map(|i| x[i * h + j]).sum::<f64>() / n as f64)
      .collect(),
  };
  let len = out.iter().map(|v| v * v).sum::<f64>().sqrt();
  out.iter_mut().for_each(|v| *v /= len);
  out
}

const TEXTS: [&str; 9] = [
  "",
  "the cat",
  "a fast vector database for rust and python",
  "Meaning, not keywords! Search notes; the agent asks?",
  "zzzz qqqq xylophone",
  "the dog the cat the dog the cat the dog the cat the dog the cat the \
   dog the cat the dog the cat the dog the cat the dog the cat the dog \
   the cat the dog the cat",
  "1234567890",
  "ünïcödé çafé 向量",
  "x",
];

fn check(cfg: TinyConfig, pool: Pooling, max_tokens: usize) {
  let dir = temp(&format!("{}-{:?}-{max_tokens}", cfg.act, pool));
  let w = write_model(&dir, &cfg, 7).unwrap();
  let settings = ModelSettings::new(pool).max_tokens(max_tokens);
  let e = Embedder::open(&dir, &settings, 3).unwrap();
  assert_eq!(e.dim(), cfg.hidden);
  let got = e.embed(&TEXTS).unwrap();
  for (text, v) in TEXTS.iter().zip(&got) {
    let ids = e.token_ids(text).unwrap();
    assert!(ids.len() <= max_tokens);
    assert_eq!(ids[0], 2, "starts with [CLS]");
    assert_eq!(*ids.last().unwrap(), 3, "ends with [SEP]");
    let want = reference(&w, &cfg, &ids, pool);
    for (g, w) in v.iter().zip(&want) {
      assert!(
        (f64::from(*g) - w).abs() < 2e-5,
        "{:?} {pool:?} {text:?}: {g} vs {w}",
        cfg.act
      );
    }
  }
  // Same numbers with one thread, and from a second call.
  let one = Embedder::open(&dir, &settings, 1).unwrap();
  assert_eq!(one.embed(&TEXTS).unwrap(), got);
  assert_eq!(e.embed(&TEXTS).unwrap(), got);
  std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn cls_pooling_matches_the_reference() {
  check(TinyConfig::default(), Pooling::Cls, 64);
}

#[test]
fn mean_pooling_matches_the_reference() {
  check(TinyConfig::default(), Pooling::Mean, 64);
}

#[test]
fn truncated_texts_match_the_reference() {
  check(TinyConfig::default(), Pooling::Mean, 12);
  check(TinyConfig::default(), Pooling::Cls, 5);
}

#[test]
fn activations_match_the_reference() {
  for act in ["gelu_new", "relu"] {
    check(
      TinyConfig {
        act,
        ..TinyConfig::default()
      },
      Pooling::Cls,
      64,
    );
  }
}

/// Many texts: several groups of stacked texts, longest first, results
/// in input order.
#[test]
fn many_texts_keep_their_order() {
  let cfg = TinyConfig {
    hidden: 16,
    heads: 2,
    intermediate: 32,
    layers: 1,
    max_positions: 512,
    act: "gelu",
  };
  let dir = temp("many");
  let w = write_model(&dir, &cfg, 3).unwrap();
  let e = Embedder::open(&dir, &ModelSettings::new(Pooling::Mean), 4).unwrap();
  let texts: Vec<String> = (0..300)
    .map(|i| "the cat a dog ".repeat(i % 37 + 1) + &i.to_string())
    .collect();
  let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
  let got = e.embed(&refs).unwrap();
  assert_eq!(got.len(), 300);
  for i in [0, 1, 36, 37, 150, 299] {
    let want =
      reference(&w, &cfg, &e.token_ids(refs[i]).unwrap(), Pooling::Mean);
    for (g, w) in got[i].iter().zip(&want) {
      assert!((f64::from(*g) - w).abs() < 2e-5, "text {i}");
    }
  }
  assert!(e.embed(&[]).unwrap().is_empty());
  std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn prefixes_are_put_in_front() {
  let dir = temp("prefix");
  write_model(&dir, &TinyConfig::default(), 1).unwrap();
  let s = ModelSettings::new(Pooling::Cls)
    .query_prefix("search: ")
    .document_prefix("note: ");
  let e = Embedder::open(&dir, &s, 2).unwrap();
  assert_eq!(
    e.embed_query("cat").unwrap(),
    e.embed(&["search: cat"]).unwrap()[0]
  );
  assert_eq!(
    e.embed_documents(&["cat"]).unwrap(),
    e.embed(&["note: cat"]).unwrap()
  );
  std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn bad_models_are_refused() {
  let dir = temp("bad");
  write_model(&dir, &TinyConfig::default(), 1).unwrap();
  let s = ModelSettings::new(Pooling::Cls);
  // More tokens than the model has positions.
  let err = Embedder::open(&dir, &s.clone().max_tokens(513), 1).unwrap_err();
  assert!(err.to_string().contains("max_tokens"), "{err}");
  // Missing file.
  std::fs::remove_file(dir.join("tokenizer.json")).unwrap();
  let err = Embedder::open(&dir, &s, 1).unwrap_err();
  assert!(matches!(err, muninn_core::Error::NotFound(_)), "{err}");
  // Not a BERT encoder.
  write_model(&dir, &TinyConfig::default(), 1).unwrap();
  let cfg = std::fs::read_to_string(dir.join("config.json")).unwrap();
  std::fs::write(
    dir.join("config.json"),
    cfg.replace("\"bert\"", "\"llama\""),
  )
  .unwrap();
  let err = Embedder::open(&dir, &s, 1).unwrap_err();
  assert!(err.to_string().contains("llama"), "{err}");
  // Damaged weights.
  write_model(&dir, &TinyConfig::default(), 1).unwrap();
  let w = std::fs::read(dir.join("model.safetensors")).unwrap();
  std::fs::write(dir.join("model.safetensors"), &w[..w.len() / 2]).unwrap();
  assert!(Embedder::open(&dir, &s, 1).is_err());
  std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn weights_hash_is_the_files() {
  let dir = temp("hash");
  write_model(&dir, &TinyConfig::default(), 1).unwrap();
  let e = Embedder::open(&dir, &ModelSettings::new(Pooling::Cls), 1).unwrap();
  let want = muninn_embed::sha256_file(&dir.join("model.safetensors")).unwrap();
  assert_eq!(e.weights_sha256(), want);
  assert_eq!(
    muninn_embed::sha256_hex(b"abc"),
    "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
  );
  std::fs::remove_dir_all(&dir).unwrap();
}
