//! Scale test of the whole engine: builds a collection of many millions
//! of synthetic vectors through `Collection::upsert` and measures ingest
//! time, disk use, memory, recall and queries per second.
//!
//! Vectors are clustered Gaussian data (1000 centres, unit spread around
//! each, a third of that within a cluster), generated from the document
//! id, so nothing has to be held in memory and every run sees the same
//! data. Exact neighbours for the queries come from one streaming
//! brute-force pass over all vectors and are cached next to the
//! database. Every document's payload holds `c = id % 10`, declared
//! filterable, so filtered search (10% of documents) is measured too.
//!
//! ```text
//! cargo run --release -p muninn-bench --example scale -- \
//!   build --dir /data/scale --n 10000000 --dim 128
//! cargo run --release -p muninn-bench --example scale -- \
//!   query --dir /data/scale --threads 4
//! ```
//!
//! `cold` measures the first searches after a cold start: it drops the
//! database's files from the page cache (`posix_fadvise(DONTNEED)`, Linux
//! only, no root needed), opens it without and with `Options::preload`
//! and `Options::lock_memory`, and times each of the first queries.
//!
//! ```text
//! cargo run --release -p muninn-bench --example scale -- \
//!   cold --dir /data/scale --queries 1000 --runs 3
//! ```
//!
//! `query` reopens an existing database, so it can run in a memory
//! limited cgroup (`systemd-run --scope -p MemoryMax=2G ...`) to measure
//! a collection that does not fit in the page cache. Results are printed
//! and written as JSON (`--out`).

use std::collections::BinaryHeap;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use clap::{Parser, Subcommand};
use muninn::{
  Database, Document, FieldSpec, Filter, Id, IndexKind, Metric, Options,
  Quantization, Query, Schema, VectorField,
};
use rayon::prelude::*;
use serde_json::{Value, json};

const CENTRES: u64 = 1000;
const QUERY_BASE: u64 = 1 << 40;
const K: usize = 10;

#[derive(Parser)]
struct Cli {
  #[command(subcommand)]
  cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
  /// Creates the collection and ingests `n` documents.
  Build {
    #[arg(long)]
    dir: PathBuf,
    #[arg(long, default_value_t = 10_000_000)]
    n: u64,
    #[arg(long, default_value_t = 128)]
    dim: usize,
    /// Documents per upsert.
    #[arg(long, default_value_t = 1000)]
    batch: usize,
    /// `none` or `sq8`.
    #[arg(long, default_value = "none")]
    quant: String,
    /// Merge everything into one segment at the end.
    #[arg(long)]
    compact: bool,
    #[arg(long)]
    out: Option<PathBuf>,
  },
  /// Reopens the collection and merges it into one segment.
  Compact {
    #[arg(long)]
    dir: PathBuf,
    #[arg(long)]
    out: Option<PathBuf>,
  },
  /// Reopens the collection and measures searches.
  Query {
    #[arg(long)]
    dir: PathBuf,
    #[arg(long, default_value_t = 200)]
    queries: usize,
    #[arg(long, default_value = "32,64,128,256")]
    ef: String,
    #[arg(long, default_value_t = 4)]
    threads: usize,
    /// Stop each measurement after this many seconds (slow cold runs).
    #[arg(long, default_value_t = 60)]
    max_secs: u64,
    /// Runs every query once before measuring (page in what a warm,
    /// long-running process would have in memory).
    #[arg(long)]
    warmup: bool,
    #[arg(long)]
    out: Option<PathBuf>,
  },
  /// Evicts the files from the page cache, reopens the collection and
  /// times the first queries, per mode (`none`, `preload`, `lock`).
  Cold {
    #[arg(long)]
    dir: PathBuf,
    #[arg(long, default_value_t = 1000)]
    queries: usize,
    #[arg(long, default_value_t = 64)]
    ef: usize,
    /// Runs per mode; the modes alternate.
    #[arg(long, default_value_t = 3)]
    runs: usize,
    #[arg(long, default_value = "none,preload,lock")]
    modes: String,
    #[arg(long)]
    out: Option<PathBuf>,
  },
}

fn mix(mut z: u64) -> u64 {
  z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
  z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
  z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
  z ^ (z >> 31)
}

/// Standard normal values from a seed (Box-Muller).
fn normals(seed: u64, out: &mut [f32], scale: f32) {
  let mut s = mix(seed);
  let mut i = 0;
  while i < out.len() {
    s = mix(s);
    let u1 = ((s >> 11) as f64 + 1.0) / (1u64 << 53) as f64;
    s = mix(s);
    let u2 = (s >> 11) as f64 / (1u64 << 53) as f64;
    let r = (-2.0 * u1.ln()).sqrt();
    let t = std::f64::consts::TAU * u2;
    out[i] += (r * t.cos()) as f32 * scale;
    if i + 1 < out.len() {
      out[i + 1] += (r * t.sin()) as f32 * scale;
    }
    i += 2;
  }
}

/// The vector of document (or query) `id`.
fn vector(id: u64, dim: usize, out: &mut [f32]) {
  out[..dim].fill(0.0);
  let centre = mix(id ^ 0x5eed) % CENTRES;
  normals(centre.wrapping_mul(7919) ^ 0xc0ffee, &mut out[..dim], 1.0);
  normals(id, &mut out[..dim], 0.35);
}

fn schema(dim: usize, quant: Quantization) -> Schema {
  let v = VectorField::hnsw(dim, Metric::L2)
    .quantization(quant)
    .index(IndexKind::hnsw(16, 200));
  Schema::vector(v).filterable(FieldSpec::integer("c"))
}

fn options() -> Options {
  Options::default().sync_every(Duration::from_millis(10))
}

fn status_kib(field: &str) -> Option<u64> {
  std::fs::read_to_string("/proc/self/status")
    .ok()?
    .lines()
    .find(|l| l.starts_with(field))?
    .split_whitespace()
    .nth(1)?
    .parse()
    .ok()
}

fn io_read_bytes() -> Option<u64> {
  std::fs::read_to_string("/proc/self/io")
    .ok()?
    .lines()
    .find(|l| l.starts_with("read_bytes:"))?
    .split_whitespace()
    .nth(1)?
    .parse()
    .ok()
}

fn dir_size(p: &Path) -> u64 {
  let Ok(m) = std::fs::metadata(p) else {
    return 0;
  };
  if m.is_file() {
    return m.len();
  }
  std::fs::read_dir(p)
    .map(|rd| rd.flatten().map(|e| dir_size(&e.path())).sum())
    .unwrap_or(0)
}

fn gib(b: u64) -> f64 {
  b as f64 / (1u64 << 30) as f64
}

fn meta_path(dir: &Path) -> PathBuf {
  dir.join("scale-meta.json")
}

fn build(
  dir: &Path,
  n: u64,
  dim: usize,
  batch: usize,
  quant: &str,
  compact: bool,
) -> Value {
  let q = match quant {
    "sq8" => Quantization::Sq8,
    _ => Quantization::None,
  };
  let _ = std::fs::remove_dir_all(dir);
  let db = Database::open(dir, options()).unwrap();
  let c = db.create_collection("scale", schema(dim, q)).unwrap();
  let start = Instant::now();
  let mut last_report = Instant::now();
  let mut buf = vec![0f32; dim];
  let mut id = 0u64;
  while id < n {
    let end = (id + batch as u64).min(n);
    let docs: Vec<Document> = (id..end)
      .map(|i| {
        vector(i, dim, &mut buf);
        Document::new(i)
          .vector(buf.clone())
          .payload(json!({"c": i % 10}))
      })
      .collect();
    c.upsert(&docs).unwrap();
    id = end;
    if last_report.elapsed() > Duration::from_secs(60) {
      last_report = Instant::now();
      let st = c.stats().unwrap();
      eprintln!(
        "{:>7.0}s {id} docs ({:.0}/s), {} segments, {} pending flushes, \
         rss {:.1} GiB, dir {:.1} GiB",
        start.elapsed().as_secs_f64(),
        id as f64 / start.elapsed().as_secs_f64(),
        st.segments.len(),
        st.pending_flushes,
        gib(status_kib("VmRSS:").unwrap_or(0) << 10),
        gib(dir_size(dir)),
      );
    }
  }
  let upsert_s = start.elapsed().as_secs_f64();
  let t = Instant::now();
  c.flush().unwrap();
  let flush_s = t.elapsed().as_secs_f64();
  // Background merges give flushed segments their graphs; wait until
  // every segment has one (small ones may stay exact) and the segment
  // list has not changed for 30 s.
  let t = Instant::now();
  let mut prev = Vec::new();
  let mut stable_since = Instant::now();
  loop {
    std::thread::sleep(Duration::from_secs(5));
    let st = c.stats().unwrap();
    let segs: Vec<(u64, &str)> =
      st.segments.iter().map(|s| (s.id, s.vector_index)).collect();
    let graphs = st
      .segments
      .iter()
      .all(|s| s.vector_index == "hnsw" || s.docs < 10_000);
    if segs != prev || !graphs {
      prev = segs;
      stable_since = Instant::now();
    } else if stable_since.elapsed() > Duration::from_secs(30) {
      break;
    }
  }
  let settle_s = t.elapsed().as_secs_f64() - 30.0;
  let mut compact_s = None;
  if compact {
    let t = Instant::now();
    c.compact().unwrap();
    compact_s = Some(t.elapsed().as_secs_f64());
  }
  let st = c.stats().unwrap();
  let segments: Vec<Value> = st
    .segments
    .iter()
    .map(|s| json!({"docs": s.docs, "index": s.vector_index}))
    .collect();
  let total_s = start.elapsed().as_secs_f64();
  let r = json!({
    "n": n,
    "dim": dim,
    "quantization": quant,
    "batch": batch,
    "durability": "sync every 10 ms",
    "upsert_seconds": upsert_s,
    "upsert_docs_per_second": n as f64 / upsert_s,
    "flush_seconds": flush_s,
    "background_merge_seconds_after_flush": settle_s,
    "compact_seconds": compact_s,
    "total_ingest_seconds": total_s,
    "live_docs": st.live_docs,
    "segments": segments,
    "dir_bytes": dir_size(dir),
    "raw_vector_bytes": n * dim as u64 * 4,
    "peak_rss_bytes": status_kib("VmHWM:").map(|k| k << 10),
    "rss_bytes_end": status_kib("VmRSS:").map(|k| k << 10),
  });
  drop(c);
  drop(db);
  std::fs::write(
    meta_path(dir),
    serde_json::to_vec_pretty(&json!({"n": n, "dim": dim})).unwrap(),
  )
  .unwrap();
  r
}

struct Cand(f32, u64);
impl PartialEq for Cand {
  fn eq(&self, o: &Self) -> bool {
    self.cmp(o) == std::cmp::Ordering::Equal
  }
}
impl Eq for Cand {}
impl PartialOrd for Cand {
  fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
    Some(self.cmp(o))
  }
}
impl Ord for Cand {
  fn cmp(&self, o: &Self) -> std::cmp::Ordering {
    self.0.total_cmp(&o.0).then(self.1.cmp(&o.1))
  }
}

/// Exact top-k for every query, unfiltered and with `c = 3`, in one
/// streaming pass over all vectors. Cached in `dir`.
fn ground_truth(
  dir: &Path,
  n: u64,
  dim: usize,
  qs: &[Vec<f32>],
) -> (Vec<Vec<u64>>, Vec<Vec<u64>>) {
  let path = dir.join(format!("scale-gt-{}.json", qs.len()));
  if let Ok(b) = std::fs::read(&path) {
    let v: Value = serde_json::from_slice(&b).unwrap();
    let get = |k: &str| -> Vec<Vec<u64>> {
      serde_json::from_value(v[k].clone()).unwrap()
    };
    return (get("all"), get("filtered"));
  }
  let t = Instant::now();
  type Heaps = Vec<(BinaryHeap<Cand>, BinaryHeap<Cand>)>;
  let empty = || -> Heaps {
    qs.iter()
      .map(|_| (BinaryHeap::new(), BinaryHeap::new()))
      .collect()
  };
  let push = |h: &mut BinaryHeap<Cand>, c: Cand| {
    if h.len() < K {
      h.push(c);
    } else if c < *h.peek().unwrap() {
      h.pop();
      h.push(c);
    }
  };
  let chunk = 100_000u64;
  let heaps = (0..n.div_ceil(chunk))
    .into_par_iter()
    .fold(empty, |mut hs, ch| {
      let mut v = vec![0f32; dim];
      for i in ch * chunk..((ch + 1) * chunk).min(n) {
        vector(i, dim, &mut v);
        for (q, h) in qs.iter().zip(hs.iter_mut()) {
          let d = muninn::simd::l2sq(q, &v);
          if i % 10 == 3 {
            push(&mut h.1, Cand(d, i));
          }
          push(&mut h.0, Cand(d, i));
        }
      }
      hs
    })
    .reduce(empty, |mut a, b| {
      for (x, y) in a.iter_mut().zip(b) {
        for c in y.0 {
          push(&mut x.0, c);
        }
        for c in y.1 {
          push(&mut x.1, c);
        }
      }
      a
    });
  let ids = |h: BinaryHeap<Cand>| -> Vec<u64> {
    h.into_sorted_vec().into_iter().map(|c| c.1).collect()
  };
  let (all, filtered): (Vec<_>, Vec<_>) =
    heaps.into_iter().map(|(a, f)| (ids(a), ids(f))).unzip();
  eprintln!("ground truth: {:.0}s", t.elapsed().as_secs_f64());
  std::fs::write(
    &path,
    serde_json::to_vec(&json!({"all": all, "filtered": filtered})).unwrap(),
  )
  .unwrap();
  (all, filtered)
}

fn recall(got: &[Id], want: &[u64]) -> f64 {
  let hit = got
    .iter()
    .filter(|id| matches!(id, Id::U64(x) if want.contains(x)))
    .count();
  hit as f64 / want.len().max(1) as f64
}

fn pct(sorted: &[f64], p: f64) -> f64 {
  if sorted.is_empty() {
    return 0.0;
  }
  sorted[((sorted.len() - 1) as f64 * p).round() as usize]
}

fn query(
  dir: &Path,
  nq: usize,
  efs: &[usize],
  threads: usize,
  max_secs: u64,
  warmup: bool,
) -> Value {
  let meta: Value =
    serde_json::from_slice(&std::fs::read(meta_path(dir)).unwrap()).unwrap();
  let n = meta["n"].as_u64().unwrap();
  let dim = meta["dim"].as_u64().unwrap() as usize;
  let qs: Vec<Vec<f32>> = (0..nq as u64)
    .map(|i| {
      let mut v = vec![0f32; dim];
      vector(QUERY_BASE + i, dim, &mut v);
      v
    })
    .collect();
  let (gt, gt_f) = ground_truth(dir, n, dim, &qs);
  let read0 = io_read_bytes();
  let t = Instant::now();
  let db = Database::open(dir, options()).unwrap();
  let c = db.collection("scale").unwrap();
  let open_s = t.elapsed().as_secs_f64();
  let pool = rayon::ThreadPoolBuilder::new()
    .num_threads(threads)
    .build()
    .unwrap();
  let mut warmup_s = None;
  if warmup {
    let t = Instant::now();
    for q in &qs {
      c.search(&Query::vector(q.clone()).k(K).ef(256)).unwrap();
      c.search(&Query::vector(q.clone()).k(K).filter(Filter::eq("c", 3)))
        .unwrap();
    }
    warmup_s = Some(t.elapsed().as_secs_f64());
  }
  let mut points = Vec::new();
  let mut point = 0u64;
  for filtered in [false, true] {
    for &ef in efs {
      let mk = |q: &Vec<f32>| {
        let q = Query::vector(q.clone()).k(K).ef(ef);
        if filtered {
          q.filter(Filter::eq("c", 3))
        } else {
          q
        }
      };
      let want = if filtered { &gt_f } else { &gt };
      // One thread: latency and recall.
      let deadline = Instant::now() + Duration::from_secs(max_secs);
      let mut lat = Vec::new();
      let mut rec = 0.0;
      let mut done = 0;
      for (q, w) in qs.iter().zip(want) {
        let t = Instant::now();
        let hits = c.search(&mk(q)).unwrap();
        lat.push(t.elapsed().as_secs_f64() * 1e3);
        let ids: Vec<Id> = hits.into_iter().map(|h| h.id).collect();
        rec += recall(&ids, w);
        done += 1;
        if Instant::now() > deadline {
          break;
        }
      }
      let single_qps = done as f64 / (lat.iter().sum::<f64>() / 1e3);
      lat.sort_by(f64::total_cmp);
      // `threads` threads: throughput over fresh queries (never searched
      // before, so a cold run stays cold), spread over the pool, for at
      // most `max_secs` or three times the query set.
      point += 1;
      let fresh: Vec<Vec<f32>> = (0..3 * nq as u64)
        .map(|i| {
          let mut v = vec![0f32; dim];
          vector(QUERY_BASE + point * 1_000_000 + i, dim, &mut v);
          v
        })
        .collect();
      let deadline = Instant::now() + Duration::from_secs(max_secs);
      let t = Instant::now();
      let mut total = 0usize;
      for chunk in fresh.chunks(8 * threads) {
        pool.install(|| {
          chunk.par_iter().for_each(|q| {
            c.search(&mk(q)).unwrap();
          })
        });
        total += chunk.len();
        if Instant::now() > deadline {
          break;
        }
      }
      let multi_qps = total as f64 / t.elapsed().as_secs_f64();
      let p = json!({
        "filter": if filtered { "c = 3 (10%)" } else { "none" },
        "ef": ef,
        "queries": done,
        "queries_threads": total,
        "recall_at_10": rec / done as f64,
        "qps_1_thread": single_qps,
        "qps_threads": multi_qps,
        "threads": threads,
        "latency_ms_p50": pct(&lat, 0.5),
        "latency_ms_p99": pct(&lat, 0.99),
      });
      eprintln!("{p}");
      points.push(p);
    }
  }
  let read = io_read_bytes().zip(read0).map(|(a, b)| a.saturating_sub(b));
  let cg = std::fs::read_to_string("/proc/self/cgroup").unwrap_or_default();
  json!({
    "n": n,
    "dim": dim,
    "open_seconds": open_s,
    "warmup_seconds": warmup_s,
    "points": points,
    "disk_read_bytes": read,
    "peak_rss_bytes": status_kib("VmHWM:").map(|k| k << 10),
    "dir_bytes": dir_size(dir),
    "cgroup": cg.trim(),
    "memory_max": cgroup_memory_max(&cg),
  })
}

fn cgroup_memory_max(cg: &str) -> Option<String> {
  let rel = cg.lines().find_map(|l| l.strip_prefix("0::"))?;
  std::fs::read_to_string(format!("/sys/fs/cgroup{rel}/memory.max"))
    .ok()
    .map(|s| s.trim().to_string())
}

fn compact_all(dir: &Path) -> Value {
  let db = Database::open(dir, options()).unwrap();
  let c = db.collection("scale").unwrap();
  let before = dir_size(dir);
  let t = Instant::now();
  c.compact().unwrap();
  let compact_s = t.elapsed().as_secs_f64();
  let st = c.stats().unwrap();
  let segments: Vec<Value> = st
    .segments
    .iter()
    .map(|s| json!({"docs": s.docs, "index": s.vector_index}))
    .collect();
  drop(c);
  drop(db);
  json!({
    "compact_seconds": compact_s,
    "segments": segments,
    "dir_bytes_before": before,
    "dir_bytes": dir_size(dir),
    "peak_rss_bytes": status_kib("VmHWM:").map(|k| k << 10),
  })
}

/// Drops every file under `dir` from the page cache. Nothing may have
/// them mapped (mapped pages stay).
#[cfg(target_os = "linux")]
fn evict_dir(dir: &Path) {
  use std::os::fd::AsRawFd;
  for e in std::fs::read_dir(dir).unwrap().flatten() {
    let p = e.path();
    if p.is_dir() {
      evict_dir(&p);
      continue;
    }
    let f = std::fs::File::open(&p).unwrap();
    // SAFETY: a valid open descriptor; DONTNEED only drops clean cached
    // pages and never changes the file.
    let rc = unsafe {
      libc::posix_fadvise(f.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED)
    };
    assert_eq!(rc, 0, "posix_fadvise on {}", p.display());
  }
}

#[cfg(not(target_os = "linux"))]
fn evict_dir(_dir: &Path) {
  panic!("cold needs Linux (posix_fadvise) to empty the page cache");
}

fn mean(v: &[f64]) -> f64 {
  v.iter().sum::<f64>() / v.len().max(1) as f64
}

/// Latency summary of `ms` (in query order) in milliseconds.
fn latency(ms: &[f64]) -> Value {
  let mut sorted = ms.to_vec();
  sorted.sort_by(f64::total_cmp);
  json!({
    "first_ms": ms.first(),
    "first_10_mean_ms": mean(&ms[..ms.len().min(10)]),
    "first_100_mean_ms": mean(&ms[..ms.len().min(100)]),
    "mean_ms": mean(ms),
    "p50_ms": pct(&sorted, 0.5),
    "p99_ms": pct(&sorted, 0.99),
    "max_ms": sorted.last(),
    "total_seconds": ms.iter().sum::<f64>() / 1e3,
  })
}

fn cold(dir: &Path, nq: usize, ef: usize, runs: usize, modes: &str) -> Value {
  let meta: Value =
    serde_json::from_slice(&std::fs::read(meta_path(dir)).unwrap()).unwrap();
  let n = meta["n"].as_u64().unwrap();
  let dim = meta["dim"].as_u64().unwrap() as usize;
  let qs: Vec<Vec<f32>> = (0..nq as u64)
    .map(|i| {
      let mut v = vec![0f32; dim];
      vector(QUERY_BASE + i, dim, &mut v);
      v
    })
    .collect();
  // Computed from the generated vectors, not from the database files, so
  // it warms nothing.
  let (gt, _) = ground_truth(dir, n, dim, &qs);
  let modes: Vec<&str> = modes.split(',').map(str::trim).collect();
  let mut results = Vec::new();
  for run in 0..runs {
    for &mode in &modes {
      let o = match mode {
        "none" => options(),
        "preload" => options().preload(true),
        "lock" => options().lock_memory(true),
        m => panic!("unknown mode {m}"),
      };
      evict_dir(dir);
      let read0 = io_read_bytes();
      let t = Instant::now();
      let db = Database::open(dir, o).unwrap();
      let c = db.collection("scale").unwrap();
      let open_s = t.elapsed().as_secs_f64();
      let st = c.stats().unwrap();
      let read_open = io_read_bytes().zip(read0).map(|(a, b)| a - b);
      let mut ms = Vec::with_capacity(nq);
      let mut rec = 0.0;
      for (q, want) in qs.iter().zip(&gt) {
        let t = Instant::now();
        let hits = c.search(&Query::vector(q.clone()).k(K).ef(ef)).unwrap();
        ms.push(t.elapsed().as_secs_f64() * 1e3);
        let ids: Vec<Id> = hits.into_iter().map(|h| h.id).collect();
        rec += recall(&ids, want);
      }
      let read_all = io_read_bytes().zip(read0).map(|(a, b)| a - b);
      // The same queries again, now warm.
      let mut warm = Vec::with_capacity(nq);
      for q in &qs {
        let t = Instant::now();
        c.search(&Query::vector(q.clone()).k(K).ef(ef)).unwrap();
        warm.push(t.elapsed().as_secs_f64() * 1e3);
      }
      let t = Instant::now();
      for _ in 0..20 {
        std::hint::black_box(c.stats().unwrap());
      }
      let stats_ms = t.elapsed().as_secs_f64() * 1e3 / 20.0;
      let r = json!({
        "mode": mode,
        "run": run,
        "open_seconds": open_s,
        "mapped_bytes": st.mapped_bytes,
        "resident_bytes_after_open": st.resident_bytes,
        "locked_bytes": st.locked_bytes,
        "disk_read_bytes_open": read_open,
        "disk_read_bytes_open_and_queries": read_all,
        "first_answer_seconds": open_s + ms[0] / 1e3,
        "cold": latency(&ms),
        "warm": latency(&warm),
        "recall_at_10": rec / nq as f64,
        "stats_call_ms": stats_ms,
      });
      eprintln!("{r}");
      results.push(r);
      drop(c);
      drop(db);
    }
  }
  json!({
    "n": n,
    "dim": dim,
    "ef": ef,
    "k": K,
    "queries": nq,
    "threads": "1 (queries one after another)",
    "dir_bytes": dir_size(dir),
    "results": results,
  })
}

fn main() {
  let cli = Cli::parse();
  let (r, out) = match cli.cmd {
    Cmd::Build {
      dir,
      n,
      dim,
      batch,
      quant,
      compact,
      out,
    } => (build(&dir, n, dim, batch, &quant, compact), out),
    Cmd::Compact { dir, out } => (compact_all(&dir), out),
    Cmd::Query {
      dir,
      queries,
      ef,
      threads,
      max_secs,
      warmup,
      out,
    } => {
      let efs: Vec<usize> =
        ef.split(',').map(|s| s.trim().parse().unwrap()).collect();
      (query(&dir, queries, &efs, threads, max_secs, warmup), out)
    }
    Cmd::Cold {
      dir,
      queries,
      ef,
      runs,
      modes,
      out,
    } => (cold(&dir, queries, ef, runs, &modes), out),
  };
  let text = serde_json::to_string_pretty(&r).unwrap();
  println!("{text}");
  if let Some(p) = out {
    std::fs::write(p, text).unwrap();
  }
}
