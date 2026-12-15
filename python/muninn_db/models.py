"""Embedding models: which ones muninn knows, where they live, how to
download one, and turning text into vectors without a collection.

    import muninn_db

    muninn_db.fetch_model("bge-small-en-v1.5")   # once, about 130 MB
    vectors = muninn_db.embed(["first note", "second note"],
                              model="bge-small-en-v1.5")
    query = muninn_db.embed("what did I note?", model="bge-small-en-v1.5",
                            query=True)

muninn never downloads anything by itself: `fetch_model` (or the
command `muninn model fetch`) does, from the Hugging Face revision muninn
pins, and checks every file against its published SHA-256. The models
run on ONNX Runtime, which the wheels ship (`onnxruntime_version()`).
"""

from __future__ import annotations

import hashlib
import os
import pathlib
import sys
import threading
import urllib.request
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from ._muninn import (
  Embedder,
  default_models_dir,
  known_models_list,
  onnxruntime_version,
)
from .errors import InvalidArgumentError, NotFoundError

__all__ = ["Embedder", "embed", "fetch_model", "known_models",
           "models_dir", "onnxruntime_version"]

PathLike = Union[str, "os.PathLike[str]"]

def known_models() -> List[Dict[str, Any]]:
  """The models muninn knows by name: name, description, dim, pooling,
  normalize, max_tokens, query_prefix, document_prefix, license, repo,
  revision and files (name, sha256, size, url)."""
  return known_models_list()

def models_dir() -> Optional[pathlib.Path]:
  """The default models directory: the MUNINN_MODELS environment
  variable, else muninn/models in the user's data directory
  (~/.local/share on Linux, %LOCALAPPDATA% on Windows). None if neither
  is known."""
  d = default_models_dir()
  return None if d is None else pathlib.Path(d)

def _dir(models: Optional[PathLike]) -> pathlib.Path:
  if models is not None:
    return pathlib.Path(models)
  d = models_dir()
  if d is None:
    raise InvalidArgumentError(
        "no models directory: pass models_dir or set MUNINN_MODELS")
  return d

def _sha256(path: pathlib.Path) -> str:
  h = hashlib.sha256()
  with open(path, "rb") as f:
    for chunk in iter(lambda: f.read(1 << 20), b""):
      h.update(chunk)
  return h.hexdigest()

def fetch_model(name: str, models_dir: Optional[PathLike] = None, *,
                quiet: bool = False) -> pathlib.Path:
  """Downloads the known model `name` into `models_dir` (default:
  `models_dir()`) unless it is there already, checks every file's size
  and SHA-256, and returns the model's directory. A file that does not
  match is never kept."""
  model = next((m for m in known_models() if m["name"] == name), None)
  if model is None:
    raise NotFoundError(
        f"no known model is called {name!r} (known: "
        f"{', '.join(m['name'] for m in known_models())})")
  target = _dir(models_dir) / name
  target.mkdir(parents=True, exist_ok=True)
  for f in model["files"]:
    path = target / f["name"]
    if (path.exists() and path.stat().st_size == f["size"]
        and _sha256(path) == f["sha256"]):
      continue
    if not quiet:
      print(f"{name}: downloading {f['name']} "
            f"({f['size'] / (1 << 20):.0f} MiB)", file=sys.stderr)
    part = target / f".{f['name']}.part"
    h = hashlib.sha256()
    size = 0
    req = urllib.request.Request(
        f["url"], headers={"User-Agent": "muninn-db"})
    # Streamed to disk while hashed; renamed into place only if it
    # matches.
    with urllib.request.urlopen(req, timeout=60) as r, \
        open(part, "wb") as out:
      for chunk in iter(lambda: r.read(1 << 20), b""):
        h.update(chunk)
        size += len(chunk)
        out.write(chunk)
      out.flush()
      os.fsync(out.fileno())
    if size != f["size"] or h.hexdigest() != f["sha256"]:
      part.unlink()
      raise InvalidArgumentError(
          f"{f['url']}: got {size} bytes with SHA-256 {h.hexdigest()}, "
          f"expected {f['size']} bytes with SHA-256 {f['sha256']}; "
          f"nothing was kept")
    os.replace(part, path)
  return target

_EMBEDDERS: Dict[Tuple[str, str], Embedder] = {}
_LOCK = threading.Lock()

def embed(texts: Union[str, Sequence[str]], *, model: str,
          query: bool = False,
          models_dir: Optional[PathLike] = None) -> np.ndarray:
  """Vectors of `texts` with the known model `model`, as float32: a
  `(n, dim)` array for a list of texts, a `(dim,)` array for one str.
  With `query=True` the texts are search queries (the model's query
  prefix goes in front), else documents. The model stays loaded for the
  next call; use `Embedder` for other models and settings."""
  key = (model, str(_dir(models_dir)))
  with _LOCK:
    e = _EMBEDDERS.get(key)
    if e is None:
      e = Embedder(model, models_dir=key[1])
      _EMBEDDERS[key] = e
  if isinstance(texts, str):
    if query:
      return e.embed_query(texts)
    return e.embed_documents([texts])[0]
  if query:
    if not texts:
      return np.zeros((0, e.dim), dtype=np.float32)
    return np.stack([e.embed_query(t) for t in texts])
  return e.embed_documents(list(texts))
