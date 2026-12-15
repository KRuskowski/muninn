"""Type stubs for the extension module muninn_db._muninn."""

import os
import pathlib
from typing import (
  Any,
  Literal,
  Dict,
  Iterable,
  Iterator,
  List,
  Mapping,
  Optional,
  Sequence,
  Union,
)

import numpy as np
import numpy.typing as npt

from .options import Options, Rrf, Weighted
from .schema import Schema

__version__: str

Id = Union[int, str]
"""A document id: an integer from 0 to 2**64-1, or a string."""

Ids = Union[Id, Iterable[Id], npt.NDArray[np.integer]]
Vector = Union[npt.ArrayLike, Sequence[float]]
Json = Any
"""A JSON-like value: dict (str keys), list, tuple, str, int, float,
bool, None, or numpy values."""

class Hit:
  """One search result."""

  @property
  def id(self) -> Id:
    """The document id."""
  @property
  def score(self) -> float:
    """The final score, higher is better."""
  @property
  def vector_score(self) -> Optional[float]:
    """The vector similarity, if the vector part found the document."""
  @property
  def text_score(self) -> Optional[float]:
    """The BM25 score, if the text part found the document."""
  @property
  def payload(self) -> Optional[Json]:
    """The stored payload, with `with_payload=True`."""
  def to_dict(self) -> Dict[str, Any]:
    """The hit as a dict with the keys of the HTTP API's hits."""

class Scan(Iterator[Dict[str, Any]]):
  """Documents in write order from one snapshot; see `Collection.scan`."""

  def __iter__(self) -> "Scan": ...
  def __next__(self) -> Dict[str, Any]: ...
  @property
  def cursor(self) -> str:
    """Where to continue after the documents returned so far."""
  def close(self) -> None:
    """Releases the scan's snapshot now."""

def fuse(
  vector_hits: Iterable[Union[Hit, Mapping[str, Any]]],
  text_hits: Iterable[Union[Hit, Mapping[str, Any]]],
  *,
  k: int = 10,
  fusion: Optional[Union[str, Mapping[str, Any], Rrf, Weighted]] = None,
) -> List[Hit]:
  """Combines a vector search's and a text search's hits like a hybrid
  search: matched by id, at most `k`, best first, ties in order of first
  appearance (vector hits first). Search each side for
  `hybrid_candidates(k)` hits to fuse what a hybrid search would."""

def hybrid_candidates(k: int) -> int:
  """Candidates per side of a hybrid search for `k` results: max(4k, 40)."""

class Embedder:
  """A loaded embedding model; see `muninn_db.models`."""

  def __init__(
    self,
    model: str,
    *,
    models_dir: Optional[Union[str, os.PathLike[str]]] = None,
    threads: int = 0,
    pooling: Optional[Literal["cls", "mean"]] = None,
    normalize: Optional[bool] = None,
    max_tokens: Optional[int] = None,
    query_prefix: Optional[str] = None,
    document_prefix: Optional[str] = None,
  ) -> None:
    """Loads `model`: a known model (checked against its published
    hashes), or a directory under the models directory with `pooling`
    and the other settings of its model card."""
  @property
  def model(self) -> str: ...
  @property
  def dim(self) -> int:
    """Dimensions of the vectors."""
  @property
  def sha256(self) -> Dict[str, str]:
    """SHA-256 of the files it loaded: "model", "tokenizer", "config"."""
  @property
  def query_prefix(self) -> str: ...
  @property
  def document_prefix(self) -> str: ...
  def embed(self, texts: Union[str, Sequence[str]]) -> npt.NDArray[np.float32]:
    """Vectors of `texts` exactly as given: a `(n, dim)` array."""
  def embed_documents(
    self, texts: Union[str, Sequence[str]]
  ) -> npt.NDArray[np.float32]:
    """Vectors of documents (with the document prefix): `(n, dim)`."""
  def embed_query(self, text: str) -> npt.NDArray[np.float32]:
    """The vector of a search query (with the query prefix): `(dim,)`."""

def known_models_list() -> List[Dict[str, Any]]:
  """The models muninn knows by name (see `muninn_db.known_models`)."""

def default_models_dir() -> Optional[str]:
  """The default models directory (see `muninn_db.models_dir`)."""

def onnxruntime_version() -> str:
  """The ONNX Runtime library's version and build, loading it if
  needed; raises UnavailableError when it cannot be loaded."""

def _set_onnxruntime_path(path: str) -> None: ...

class Collection:
  """A collection of documents, searchable by vector, text or both."""

  @property
  def database(self) -> "Database":
    """The database this collection belongs to."""
  @property
  def name(self) -> str:
    """The collection's name."""
  @property
  def schema(self) -> Schema:
    """The collection's schema."""
  def upsert(
    self,
    documents: Optional[
      Union[Mapping[str, Any], Iterable[Mapping[str, Any]]]
    ] = None,
    *,
    ids: Optional[Ids] = None,
    vectors: Optional[npt.ArrayLike] = None,
    texts: Optional[
      Union[
        Mapping[str, Sequence[Optional[str]]],
        Sequence[Optional[Mapping[str, str]]],
      ]
    ] = None,
    payloads: Optional[Sequence[Json]] = None,
    batch_size: Optional[int] = None,
  ) -> int:
    """Adds or replaces documents; returns how many were written.

    Pass `documents` (dicts with the keys `id`, `vector`, `text`,
    `payload`) or columns: `ids` plus any of `vectors` (shape
    `(n, dim)`), `texts` and `payloads`. All-or-nothing, or per
    `batch_size` documents when given.
    """
  def delete(self, ids: Ids) -> int:
    """Deletes documents; returns how many of the ids existed."""
  def write(
    self,
    upserts: Optional[
      Union[Mapping[str, Any], Iterable[Mapping[str, Any]]]
    ] = None,
    deletes: Optional[Ids] = None,
  ) -> int:
    """Deletes `deletes`, then adds or replaces `upserts`, in one
    all-or-nothing batch; returns how many of `deletes` existed."""
  def get(self, id: Id) -> Optional[Dict[str, Any]]:
    """The document (`id`, `vector`, `text`, `payload`) or None."""
  def scan(
    self,
    filter: Optional[Mapping[str, Any]] = None,
    *,
    cursor: Optional[str] = None,
  ) -> Scan:
    """Every live document (matching `filter`) in write order, as dicts
    like `get` returns, from one snapshot; continues after `cursor`."""
  def search(
    self,
    vector: Optional[Vector] = None,
    text: Optional[str] = None,
    *,
    mode: Optional[Literal["keyword", "semantic", "hybrid"]] = None,
    k: int = 10,
    filter: Optional[Mapping[str, Any]] = None,
    ids: Optional[Ids] = None,
    fusion: Optional[Union[str, Mapping[str, Any], Rrf, Weighted]] = None,
    fields: Optional[Union[str, Sequence[str]]] = None,
    with_payload: bool = False,
    ef: Optional[int] = None,
    rerank: Optional[int] = None,
    candidates: Optional[int] = None,
    boost: Optional[Mapping[str, float]] = None,
  ) -> List[Hit]:
    """Vector, keyword or hybrid search; up to `k` hits, best first.
    `mode` says how `text` alone is searched: "keyword" (BM25, the
    default), "semantic" (by meaning, with the collection's embedding
    model) or "hybrid" (both, fused). `boost` multiplies text fields'
    scores, e.g. `{"title": 4.0}`."""
  def search_batch(
    self,
    vectors: npt.ArrayLike,
    *,
    k: int = 10,
    filter: Optional[Mapping[str, Any]] = None,
    ids: Optional[Ids] = None,
    with_payload: bool = False,
    ef: Optional[int] = None,
    rerank: Optional[int] = None,
  ) -> List[List[Hit]]:
    """One vector search per row of `vectors`, run in parallel."""
  def flush(self) -> None:
    """Writes in-memory documents to disk; not needed for durability."""
  def compact(self) -> None:
    """Merges all on-disk parts, dropping deleted documents."""
  def stats(self) -> Dict[str, Any]:
    """Sizes and counters (the HTTP API's `stats` object), including
    `resident_bytes`, which asks the OS about every page of the files
    (about 0.3 ms per GiB); `len()` is the cheap way to count."""
  def __len__(self) -> int:
    """The number of documents that can be found (cheap)."""
  def __bool__(self) -> bool:
    """Whether any document can be found (cheap)."""

class Database:
  """An open muninn database: a directory of collections."""

  def __init__(
    self,
    path: Union[str, os.PathLike[str]],
    options: Optional[Union[Options, Mapping[str, Any]]] = None,
    *,
    read_only: bool = False,
    **kwargs: Any,
  ) -> None: ...
  @classmethod
  def open(
    cls,
    path: Union[str, os.PathLike[str]],
    options: Optional[Union[Options, Mapping[str, Any]]] = None,
    *,
    read_only: bool = False,
    **kwargs: Any,
  ) -> "Database":
    """Opens (creating if needed) the database in `path`; with
    `read_only=True` an existing one, for reading only, beside other
    readers. `lock_timeout=` (seconds) waits for other processes.
    With `read_only=True, beside_writer=True` it opens beside a writer
    in another process instead of keeping writers out; `refresh()` then
    shows what the writer wrote since. `preload=True` reads every
    collection into RAM before returning; `lock_memory=True` also keeps
    it locked there (see `Options`)."""
  @property
  def read_only(self) -> bool:
    """Whether the database was opened with `read_only=True`."""
  def refresh(self) -> bool:
    """Shows what a writer in another process wrote since the database
    was opened or last refreshed (opened with `read_only=True,
    beside_writer=True`); returns whether anything may have changed.
    Collections the writer created appear, those it dropped disappear
    (their `Collection` objects then raise NotFoundError); a search
    running meanwhile finishes on the state it started with. Costs a few
    file-system checks when nothing changed. Returns False at once for
    other databases."""
  @property
  def path(self) -> pathlib.Path:
    """The database directory."""
  @property
  def closed(self) -> bool:
    """Whether `close()` was called."""
  def create_collection(
    self, name: str, schema: Union[Schema, Mapping[str, Any]]
  ) -> Collection:
    """Creates a collection; raises AlreadyExistsError if it exists."""
  def collection(self, name: str) -> Collection:
    """The existing collection `name`; raises NotFoundError."""
  def get_or_create_collection(
    self, name: str, schema: Union[Schema, Mapping[str, Any]]
  ) -> Collection:
    """The collection `name`, created with `schema` if missing."""
  def list_collections(self) -> List[str]:
    """Names of all collections, sorted."""
  def drop_collection(self, name: str) -> None:
    """Deletes a collection and its files."""
  def open_failures(self) -> Dict[str, str]:
    """Collections that could not be opened, as `{name: reason}`."""
  def stats(self) -> Dict[str, Dict[str, Any]]:
    """Statistics of every collection, as `{name: stats}`."""
  def close(self) -> None:
    """Releases the database and its directory."""
  def __contains__(self, name: str) -> bool: ...
  def __enter__(self) -> "Database": ...
  def __exit__(self, *args: object) -> None: ...
