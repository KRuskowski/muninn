#!/usr/bin/env python3
"""Prints the 1.0.2-vs-1.1 comparison tables (markdown) from the result
JSON files that run.sh wrote: compare.py DIR (with DIR/1.0.2 and
DIR/1.1)."""

import json
import pathlib
import sys

TREES = ["1.0.2", "1.1"]

def load(root, name):
  return {t: json.loads((root / t / name).read_text()) for t in TREES}

def pct(a, b):
  return f"{(b / a - 1) * 100:+.1f}%" if a else "n/a"

def best(results, target, key):
  ok = [r[key] for r in results if r["recall"] >= target]
  return max(ok) if ok else None

def vector(root, name, title, build_rows):
  d = load(root, name)
  print(f"### {title}\n")
  print("| | 1.0.2 | 1.1 | change |")
  print("|---|---|---|---|")
  for label, get in build_rows:
    a, b = get(d["1.0.2"]), get(d["1.1"])
    print(f"| {label} | {a:.2f} s | {b:.2f} s | {pct(a, b)} |")
  for target in (0.95, 0.99):
    for key, threads in (("qps_1t", 1), ("qps_nt", 4)):
      a = best(d["1.0.2"]["results"], target, key)
      b = best(d["1.1"]["results"], target, key)
      if a is None or b is None:
        print(f"| QPS at recall >= {target}, {threads} thread(s) | {a} | {b} "
              "| |")
        continue
      print(f"| best QPS at recall@10 >= {target}, {threads} thread(s) | "
            f"{a:,.0f} | {b:,.0f} | {pct(a, b)} |")
  print()
  print("| ef | recall 1.0.2 | recall 1.1 | QPS 1t 1.0.2 | QPS 1t 1.1 | "
        "QPS 4t 1.0.2 | QPS 4t 1.1 | p99 us 1.0.2 | p99 us 1.1 |")
  print("|---|---|---|---|---|---|---|---|---|")
  for a, b in zip(d["1.0.2"]["results"], d["1.1"]["results"]):
    assert a["ef"] == b["ef"]
    print(f"| {a['ef']} | {a['recall']:.4f} | {b['recall']:.4f} | "
          f"{a['qps_1t']:,.0f} | {b['qps_1t']:,.0f} | {a['qps_nt']:,.0f} | "
          f"{b['qps_nt']:,.0f} | {a['latency']['p99_us']:.1f} | "
          f"{b['latency']['p99_us']:.1f} |")
  print()

def text(root, name):
  d = load(root, name)
  eng = {t: next(e for e in d[t]["engines"] if e["engine"] == "muninn-engine")
         for t in TREES}
  print("### MS MARCO, 1M passages, BM25 top 10 through the engine "
        "(`engine-text`, analyzer default, 6,980 queries)\n")
  print("| | 1.0.2 | 1.1 | change |")
  print("|---|---|---|---|")
  rows = [
    ("upsert (s)", lambda e: e["index"]["details"]["upsert_seconds"]),
    ("flush (s)", lambda e: e["index"]["details"]["flush_seconds"]),
    ("compact (s)", lambda e: e["index"]["details"]["compact_seconds"]),
    ("QPS, 1 thread", lambda e: e["search"]["qps_1t"]),
    ("QPS, 4 threads", lambda e: e["search"]["qps_nt"]),
    ("latency p50 (us)", lambda e: e["search"]["latency"]["p50_us"]),
    ("latency p99 (us)", lambda e: e["search"]["latency"]["p99_us"]),
  ]
  for label, get in rows:
    a, b = get(eng["1.0.2"]), get(eng["1.1"])
    print(f"| {label} | {a:,.2f} | {b:,.2f} | {pct(a, b)} |")
  for t in TREES:
    o = d[t]["overlap"]
    print(f"| top-10 overlap with the component index ({t}) | "
          f"mean {o['mean']}, identical sets {o['identical_sets']} | | |")
  print()

def main():
  root = pathlib.Path(sys.argv[1])
  vector(root, "sift-128-euclidean__muninn-hnsw__M16_efc200.json",
         "SIFT1M, HNSW index alone (`hnsw`, M 16, ef_construction 200)",
         [("build", lambda d: d["build"]["seconds"])])
  det = lambda k: (lambda d: d["build"]["details"][k])
  vector(root, "sift-128-euclidean__muninn-engine__M16_efc200.json",
         "SIFT1M through the engine (`engine-vector`: upsert in batches of "
         "1000, durability each, flush, compact, search)",
         [("upsert", det("upsert_seconds")), ("flush", det("flush_seconds")),
          ("compact", det("compact_seconds")),
          ("build total", lambda d: d["build"]["seconds"])])
  text(root, "msmarco-passage-1000000__engine-text-default.json")

main()
