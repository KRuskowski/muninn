#!/usr/bin/env python3
"""The comparison point of muninn-embed's benchmark: fastembed (ONNX
Runtime) on the same texts, batch sizes and thread counts as
`cargo run --release -p muninn-embed --example embed_bench`.

  pip install fastembed==0.9.1
  python scripts/embed-bench-texts.py texts.json
  python scripts/embed-bench-fastembed.py texts.json          # int8 model
  python scripts/embed-bench-fastembed.py texts.json --fp32   # float32

fastembed's `BAAI/bge-small-en-v1.5` is the quantised (int8) ONNX export
`Qdrant/bge-small-en-v1.5-onnx-Q`; `--fp32` registers BAAI's own float32
export (`onnx/model.onnx`), the same weights muninn runs.
"""

import argparse
import json
import time

from fastembed import TextEmbedding

PREFIX = "Represent this sentence for searching relevant passages: "

def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("texts")
  ap.add_argument("--fp32", action="store_true")
  ap.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4, 8])
  ap.add_argument("--cache", default=None, help="fastembed cache directory")
  ap.add_argument("--query-only", action="store_true",
                  help="time single queries only")
  args = ap.parse_args()
  d = json.load(open(args.texts))
  name = "BAAI/bge-small-en-v1.5"
  if args.fp32:
    from fastembed.common.model_description import ModelSource, PoolingType
    name = "BAAI/bge-small-en-v1.5-fp32"
    TextEmbedding.add_custom_model(
      model=name, pooling=PoolingType.CLS, normalization=True,
      sources=ModelSource(hf="BAAI/bge-small-en-v1.5"), dim=384,
      model_file="onnx/model.onnx")
  for threads in args.threads:
    m = TextEmbedding(name, threads=threads, cache_dir=args.cache)
    for kind in () if args.query_only else ("short", "long"):
      texts = d[kind] if kind == "short" else d[kind][:128]
      list(m.embed(texts[:32], batch_size=32))
      best = 0
      for _ in range(3):
        t = time.perf_counter()
        list(m.embed(texts, batch_size=32))
        best = max(best, len(texts) / (time.perf_counter() - t))
      print(f"fastembed {name} threads={threads} {kind} {best:.1f} docs/s",
            flush=True)
    # fastembed's query_embed adds no prefix for this model: the BGE
    # query prefix is put in front here, as muninn's embed_query does, so
    # both run the same tokens.
    q = PREFIX + "how do agents search notes by meaning?"
    for _ in range(5):
      list(m.embed([q]))
    ts = []
    for _ in range(50):
      t = time.perf_counter()
      list(m.embed([q]))
      ts.append(time.perf_counter() - t)
    ts.sort()
    print(f"fastembed {name} threads={threads} query p50 "
          f"{ts[25] * 1e3:.2f} ms", flush=True)

if __name__ == "__main__":
  main()
