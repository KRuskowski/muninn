#!/usr/bin/env python3
"""Records what fastembed makes of the parity texts, for muninn-embed's
test that muninn gives fastembed's vectors with the same model (the
int8 bge-small-en-v1.5 export `Qdrant/bge-small-en-v1.5-onnx-Q`, whose
vectors existing indexes hold).

  pip install fastembed==0.9.1
  python scripts/embed-reference-fastembed.py FASTEMBED_MODEL_DIR \\
    > crates/muninn-embed/tests/data/reference-fastembed.json

FASTEMBED_MODEL_DIR is the model as fastembed keeps it
(model_optimized.onnx, tokenizer.json, config.json, tokenizer_config.json,
special_tokens_map.json; the Hugging Face snapshot at revision
aa8f8b060edb00e03bfdd08813a2949946c8ba55). The texts are those of
tests/data/reference.json; fastembed embeds them with its defaults (one
batch, ONNX Runtime's own thread count).
"""

import base64
import json
import pathlib
import struct
import sys

def main():
  import fastembed
  import onnxruntime
  from fastembed import TextEmbedding

  here = pathlib.Path(__file__).resolve().parent.parent
  ref = here / "crates/muninn-embed/tests/data/reference.json"
  texts = json.loads(ref.read_text())["texts"]
  m = TextEmbedding("BAAI/bge-small-en-v1.5", specific_model_path=sys.argv[1])
  vecs = list(m.embed(texts))
  out = {
    "generator": "scripts/embed-reference-fastembed.py",
    "versions": {"fastembed": fastembed.__version__,
                 "onnxruntime": onnxruntime.__version__},
    "model": "bge-small-en-v1.5-int8",
    "vectors": [base64.b64encode(struct.pack(f"<{len(v)}f", *map(float, v)))
                .decode() for v in vecs],
  }
  json.dump(out, sys.stdout, indent=1)
  sys.stdout.write("\n")

if __name__ == "__main__":
  main()
