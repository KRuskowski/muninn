//! Embedding throughput and query latency.
//!
//! `cargo run --release -p muninn-embed --example embed_bench -- \
//!    MODEL_DIR TEXTS.json [THREADS...]`
//!
//! TEXTS.json holds `{"short": [...], "long": [...]}` (see
//! `scripts/embed-bench-texts.py`). For each thread count it embeds the
//! short texts and 128 long ones in batches of 32 (best of three runs)
//! and times 50 single queries.

use std::time::Instant;

use muninn_embed::{Embedder, ModelSettings, Pooling};

fn main() -> muninn_core::Result<()> {
  let args: Vec<String> = std::env::args().collect();
  let dir = std::path::PathBuf::from(&args[1]);
  let texts: serde_json::Value =
    serde_json::from_str(&std::fs::read_to_string(&args[2])?)
      .map_err(|e| muninn_core::Error::invalid(e.to_string()))?;
  let threads: Vec<usize> = if args.len() > 3 {
    args[3..].iter().map(|t| t.parse().unwrap_or(1)).collect()
  } else {
    vec![1, 2, 4, 8]
  };
  // A known model's settings when the directory is named like one.
  let settings = dir
    .file_name()
    .and_then(|n| n.to_str())
    .and_then(muninn_embed::known_model)
    .map_or_else(|| ModelSettings::new(Pooling::Cls), |m| m.settings());
  for t in threads {
    let e = Embedder::open(&dir, &settings, t)?;
    for kind in ["short", "long"] {
      let all: Vec<&str> = texts[kind]
        .as_array()
        .map(|a| a.iter().filter_map(|v| v.as_str()).collect())
        .unwrap_or_default();
      let all = if kind == "long" {
        &all[..128]
      } else {
        &all[..]
      };
      e.embed(&all[..32])?;
      let mut best = 0f64;
      for _ in 0..3 {
        let start = Instant::now();
        for c in all.chunks(32) {
          e.embed(c)?;
        }
        best = best.max(all.len() as f64 / start.elapsed().as_secs_f64());
      }
      println!("muninn threads={t} {kind} {best:.1} docs/s");
    }
    let q = "how do agents search notes by meaning?";
    for _ in 0..5 {
      e.embed_query(q)?;
    }
    let mut ts = Vec::new();
    for _ in 0..50 {
      let start = Instant::now();
      e.embed_query(q)?;
      ts.push(start.elapsed().as_secs_f64());
    }
    ts.sort_by(f64::total_cmp);
    println!("muninn threads={t} query p50 {:.2} ms", ts[25] * 1e3);
  }
  Ok(())
}
