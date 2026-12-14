#!/usr/bin/env python3
"""Makes the reference fixture of muninn-embed's parity tests.

For fixed texts (short, long beyond the token limit, unicode, empty), it
records what the reference implementation makes of them: the token ids of
Hugging Face `transformers` (fast tokenizer, checked against the slow,
pure-Python one) and the sentence embeddings of `sentence-transformers`
(PyTorch), normalised, for every model directory given. The Rust tests
(`crates/muninn-embed/tests/parity.rs`) compare muninn's token ids and
vectors with them.

Run it once per change of the text list or the known models, and commit
the output:

  python -m venv /tmp/ref && /tmp/ref/bin/pip install torch \
    sentence-transformers transformers
  muninn model fetch bge-small-en-v1.5 --models /tmp/models   # and others
  /tmp/ref/bin/python scripts/embed-reference.py \
    --models /tmp/models bge-small-en-v1.5 bge-base-en-v1.5 \
    all-MiniLM-L6-v2 > crates/muninn-embed/tests/data/reference.json

Vectors are stored as base64 of little-endian float32, to keep the file
small and exact.
"""

import argparse
import base64
import json
import os
import struct
import sys

LONG = (
  "muninn is an embedded vector database and full-text search engine. "
  "It stores documents that carry a vector, text fields and a JSON "
  "payload, and finds them by vector similarity, by keyword relevance, "
  "or by both at once, with filters on payload fields. "
) * 30

# Fixed texts: what users index and ask, plus the corner cases of the
# tokenizer (accents, CJK, emoji, control characters, very long words)
# and of the model (empty input, input beyond the token limit).
TEXTS = [
  "",
  "hello world",
  "Represent this sentence for searching relevant passages: how do "
  "agents search notes by meaning?",
  "The quick brown fox jumps over the lazy dog.",
  "Embedded databases run inside the application process.",
  "Wie funktioniert die hybride Suche mit Vektoren und Schlüsselwörtern?",
  "Ça coûte 12,50 € — très cher! Ünïcödé façade naïve café résumé",
  "向量数据库可以按语义搜索文档。",
  "ベクトル検索は意味で文書を見つけます",
  "Поиск по смыслу работает лучше, чем по ключевым словам.",
  "البحث الدلالي في قواعد البيانات",
  "emoji 🦀🚀 and symbols ∑ ∞ ≠ ≥ → ✓",
  "Café decomposed vs Café composed",
  "tabs\tand\nnewlines\r\nand no-break​zero-width",
  "    leading and trailing spaces    ",
  "URL https://github.com/KRuskowski/muninn/issues/51?x=1#top and "
  "e-mail someone@example.com",
  "fn main() { println!(\"{}\", 2 + 2); } // code, with_snake_case",
  "Pneumonoultramicroscopicsilicovolcanoconiosis "
  "supercalifragilisticexpialidocious",
  "a" * 300,
  LONG,
  "Q3 revenue grew 12.5% year-over-year to $4.2B; EPS was $1.07.",
  "WHY IS THIS ALL IN CAPITALS",
]

def f32_b64(values):
  return base64.b64encode(struct.pack(f"<{len(values)}f", *values)).decode()

def main():
  ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  ap.add_argument("--models", required=True,
                  help="directory holding one directory per model")
  ap.add_argument("names", nargs="+", help="model directory names")
  args = ap.parse_args()

  import sentence_transformers
  import torch
  import transformers
  from transformers import AutoTokenizer, BertTokenizer

  torch.manual_seed(0)
  out = {
    "generator": "scripts/embed-reference.py",
    "versions": {
      "torch": torch.__version__,
      "transformers": transformers.__version__,
      "sentence_transformers": sentence_transformers.__version__,
    },
    "texts": TEXTS,
    "models": {},
  }
  for name in args.names:
    path = os.path.join(args.models, name)
    model = sentence_transformers.SentenceTransformer(path, device="cpu")
    max_len = model.max_seq_length
    fast = AutoTokenizer.from_pretrained(path)
    slow = BertTokenizer.from_pretrained(path)
    ids = []
    for t in TEXTS:
      a = fast(t, truncation=True, max_length=max_len)["input_ids"]
      b = slow(t, truncation=True, max_length=max_len)["input_ids"]
      if a != b:
        print(f"{name}: fast and slow tokenizers differ on {t[:40]!r}",
              file=sys.stderr)
      ids.append(a)
    with torch.no_grad():
      vecs = model.encode(TEXTS, normalize_embeddings=True,
                          convert_to_numpy=True, batch_size=4)
    out["models"][name] = {
      "max_tokens": max_len,
      "dim": int(vecs.shape[1]),
      "token_ids": ids,
      "vectors": [f32_b64([float(x) for x in v]) for v in vecs],
    }
  json.dump(out, sys.stdout, indent=1, ensure_ascii=False)
  sys.stdout.write("\n")

if __name__ == "__main__":
  main()
