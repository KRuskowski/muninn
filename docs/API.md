# muninn HTTP API

`muninn serve --data <dir>` exposes one database over HTTP/1.1 with JSON bodies. Every endpoint is under `/v1`, except the Prometheus metrics at [`/metrics`](#metrics-get-metrics) and, with `--mcp`, the Model Context Protocol endpoint for AI agents at [`/mcp`](#mcp-post-mcp). Responses are `application/json`. Backups, restores, integrity checks and monitoring are covered in the user guide: [Backups and restore](https://kruskowski.github.io/muninn/operations/backups.html) and [Monitoring](https://kruskowski.github.io/muninn/operations/monitoring.html).

Every request needs:

- `Host` naming an allowed host (see [Security](#security)): by default `localhost`, `127.0.0.1`, `[::1]` or the host given in `--addr`.
- `Content-Type: application/json` on every request with a body (`application/x-ndjson` is also accepted for the bulk import). Other types are refused with 415.
- `Authorization: Bearer <key or token>` when the server runs with an API key (`--api-key` or `MUNINN_API_KEY`) or an access file (`--auth-config`), on every route except `GET /v1/health` (see [Authentication and permissions](#authentication-and-permissions)).

## Security

The server is meant for the machine it runs on. It listens on `127.0.0.1` by default; without an API key or access file, whoever can send it requests can read and change everything.

What it defends against:

- **Web pages in a browser on the same machine.** Any web page can make the browser send requests to `127.0.0.1`. A "simple" cross-origin POST (`text/plain` or form encoding) goes out without asking permission first, and a page that switches its own domain name to 127.0.0.1 (DNS rebinding) can even read the answers. muninn refuses both: bodies must be `application/json`, which browsers only send cross-origin after a permission check that this server never grants; requests whose `Host` names a host outside the allowed list get 403, and so do requests carrying an `Origin` header of another host (including `null`).
- **Clients that hold resources.** Request headers must arrive within `--header-timeout` (10 s), which also closes idle keep-alive connections; a request body within `--body-timeout` (60 s); a bulk import may not pause longer than `--bulk-idle-timeout` (30 s). At most `--max-connections` (512) connections are open; more are closed at once. At most `--max-requests` (256) requests run at once and `--max-bulk` (2) bulk imports; beyond that the answer is 503 with `Retry-After: 1`.
- **Memory exhaustion.** A parsed request takes several times its size in memory, so bodies are limited to `--body-limit` (16 MiB), bulk lines to `--bulk-line-limit` (1 MiB), and all bodies held at once to `--max-body-in-flight` (64 MiB; each bulk import reserves about 18 MiB of it). A body announced larger than the limit is refused with 413 before it is read; a request that would exceed the in-flight budget gets 503.

HTTPS: `muninn serve --tls-cert <pem> --tls-key <pem>` serves the same API over TLS 1.2/1.3 (HTTP/1.1), reloads the certificate when its files change or on SIGHUP, and with `--tls-client-ca <pem>` requires client certificates signed by that CA (mutual TLS); see [HTTPS and client certificates](https://kruskowski.github.io/muninn/operations/tls.html). The Host and Origin checks, the API key and all limits apply over HTTPS unchanged. Replacing the client CA file closes connections opened under the previous one (after their current request). A plain HTTP request to an HTTPS port gets `400 invalid_argument` saying to use `https://`.

To reach it from other machines, serve HTTPS or put it behind a reverse proxy that provides TLS, set an API key or an access file (see [Authentication and permissions](#authentication-and-permissions)) or require client certificates, open the port only to trusted hosts, and add the name clients use with `--allowed-host NAME` or the environment variable `MUNINN_ALLOWED_HOSTS` (comma-separated names, IPv6 addresses in brackets such as `[fd00::1]`; `--allowed-host` on the command line replaces the variable; `*` turns the Host check off; only do that with an API key, not with client certificates alone; unless every request needs a key or token (an API key, or an access file without a `[proxy]`), `*` still refuses an `Origin` that names an unlisted host, since browsers send client certificates and a signing-in proxy's session by themselves). `muninn serve` refuses to listen on any address other than a loopback one (`127.0.0.1`, `::1`, `localhost`) without an API key, access file or client certificates (`--tls-client-ca`), and warns that credentials travel unencrypted when it has keys or an access file but serves plain HTTP, unless it is started with `--insecure-no-auth` (or `MUNINN_INSECURE_NO_AUTH=1`) for a port that is protected in another way. Prefer `MUNINN_API_KEY` over `--api-key`: command lines are visible to other users of the machine.

## Authentication and permissions

With `--api-key KEY` (or `MUNINN_API_KEY`), every request except `GET /v1/health` must send `Authorization: Bearer KEY`, and may then do everything.

With an access file, `--auth-config FILE` (or `MUNINN_AUTH_CONFIG`), each caller has its own credentials and a role on some or all collections; the file is read again when it changes. The guide's [Users, roles and single sign-on](https://kruskowski.github.io/muninn/operations/auth.html) explains it with worked examples, and [docs/access.example.toml](https://github.com/KRuskowski/muninn/blob/main/docs/access.example.toml) is an annotated file. A request is identified by, in this order:

1. `Authorization: Bearer <credential>`: an API key of the file (stored there as its SHA-256), the `--api-key`, or an access token (a signed JWT) of an identity provider in the file. A token must be signed with RS256, PS256, ES256 or EdDSA by a key the provider publishes (found through `<issuer>/.well-known/openid-configuration`), name the configured issuer exactly, carry one of the configured audiences, and be within its validity times (`exp` required; 60 s leeway). Unsigned, HMAC-signed (HS256 ...) and encrypted tokens are refused. Rules in the file map the token's claims (groups, scopes, roles or any other claim) to roles. Other schemes than `Bearer` count as no credentials. An invalid credential is refused; it never falls back to step 2.
2. The user and group headers of a trusted proxy (by default Authentik's `X-authentik-username` and `X-authentik-groups`, groups separated by `|`), believed only from the proxy addresses in the file (and, with `secret_header`, only with the proxy's secret header) and mapped to roles by its rules; a request with either header more than once is refused with 401. Because such a sign-in is a browser session, every request of such a user that changes something (any method but `GET`, `HEAD`, `OPTIONS`) must send `Content-Type: application/json` (or `application/x-ndjson`), also without a body, and is refused with `403 forbidden` if its `Origin` names another host than the request's or its `Sec-Fetch-Site` is anything but `same-origin` or `none`, whatever `--allowed-host` accepts.

Roles, each including the ones before it:

| role | routes |
|---|---|
| `read` | `GET /v1/collections` and `GET /v1/stats` (both list only collections the caller may read), `GET /v1/collections/{name}`, `POST .../search`, `GET .../documents/{id}`, `GET .../documents`, `POST .../documents:scan` |
| `write` | also `POST .../documents`, `DELETE .../documents`, `POST .../documents:bulk`, `POST .../documents:write`, `POST .../flush` |
| `admin` | also `PUT` and `DELETE /v1/collections/{name}`, `POST .../compact`, `POST /v1/backup`, `GET /metrics` |

`POST /mcp` needs some role on some collection; each MCP tool then needs `read` or `write` on the collection it names (see [MCP](#mcp-post-mcp)).

A role limited to some collections allows routes with `{name}` only for those collections (403 for any other, whether or not it exists). `GET /metrics` and a backup of all collections need the role on all collections; a backup of named collections (`"collections": [...]`) needs `admin` on each of them. `GET /v1/health` is public.

Missing or invalid credentials get `401 unauthenticated` with `WWW-Authenticate: Bearer` (`Bearer error="invalid_token"` for a credential that was sent but is not valid); the message says why, for example `the token is not accepted: the token has expired`. Known callers without the permission get `403 forbidden`, with a message naming the caller, the role the request needs and the roles it has.

## Errors

Every failure returns the same body, with a matching status code:

```json
{"error": {"code": "not_found", "message": "collection \"docs\" not found"}}
```

| code | status | when |
|---|---|---|
| `invalid_argument` | 400 | malformed JSON, unknown keys, a wrong vector dimension, an invalid schema or filter, an undeclared text or filter field |
| `unauthenticated` | 401 | an API key or access file is set and the request has no valid credentials (no key, a wrong key, a token that is expired, for another audience, from another issuer, or not validly signed) |
| `forbidden` | 403 | the caller's role or collections do not allow the request; the `Host` or `Origin` header names a host that is not allowed; a backup while backups over HTTP are off, or into a path outside `--backup-dir` |
| `read_only` | 403 | a write (creating or deleting a collection, writing or deleting documents, flush, compact, backup) to a server started with `--read-only` |
| `not_found` | 404 | unknown collection, document or route |
| `method_not_allowed` | 405 | the route exists but not with this method |
| `request_timeout` | 408 | the body did not arrive within `--body-timeout`, or a bulk import paused longer than `--bulk-idle-timeout` |
| `already_exists` | 409 | creating a collection whose name is taken; a backup into a directory that is not empty |
| `payload_too_large` | 413 | the body exceeds `--body-limit` (default 16 MiB); for the bulk endpoint, one line exceeds `--bulk-line-limit` (default 1 MiB) |
| `unsupported_media_type` | 415 | a body without `Content-Type: application/json` |
| `internal` | 500 | disk errors, corrupt data, a collection that could not be opened |
| `unavailable` | 503 | too many requests, bulk imports or request bytes in flight (sent with `Retry-After`: retry after that many seconds); a collection that stopped accepting writes after a disk failure (sent without `Retry-After`: retrying does not help until the server is restarted) |

Messages say exactly what is wrong and where, for example `request body: unknown field \`limit\`, expected one of ... at line 1 column 21` or `filter at $.and[1].range.year: range bound must be a number, got a string`.

## Health and statistics

`GET /v1/health` returns `{"status": "ok", "version": "0.1.0"}`.

`GET /v1/stats` returns the statistics of every collection:

```json
{"collections": {"docs": {
  "live_docs": 1000, "deleted_docs": 12, "memtable_docs": 200,
  "pending_flushes": 0,
  "segments": [{"id": 3, "docs": 812, "deleted": 12, "vector_index": "hnsw"}],
  "last_lsn": 57, "durable_lsn": 57, "checkpoint_lsn": 41,
  "mapped_bytes": 1048576, "resident_bytes": 1048576, "locked_bytes": 0
}},
 "unavailable": {}}
```

- `live_docs`: documents that can be found.
- `deleted_docs`: deleted or replaced documents still taking space until compaction.
- `memtable_docs`: recent documents held in memory (already durable in the write-ahead log), not yet in an on-disk segment.
- `segments`: the immutable on-disk parts; `vector_index` is `hnsw`, `flat` or `none`.
- `last_lsn`, `durable_lsn`, `checkpoint_lsn`: sequence numbers of the last applied write, of the last write on stable storage, and of the last write contained in segments.
- `mapped_bytes`, `resident_bytes`, `locked_bytes`: bytes of segment files memory-mapped, how many of them are in RAM right now (on Linux the part in the page cache, on Windows the part in the server's working set), and how many are locked in RAM (`--lock-memory`). `resident_bytes` asks the OS about every page (about 0.3 ms per GiB), so only `GET /v1/stats` measures it; `GET /v1/collections/{name}` and creating a collection return it as `null`, as does any response for which the OS did not say. Searches that need parts outside RAM wait for the disk; `muninn serve --preload` reads everything in at startup. See [Keeping data in RAM](https://kruskowski.github.io/muninn/operations/memory.html).
- `unavailable`: collections whose files could not be opened when the server started, with the reason, for example `{"old": "corrupt data: ..."}`. The other collections work normally. Every endpoint of an unavailable collection answers `500 internal` with that reason; `DELETE /v1/collections/{name}` removes it.

If a disk failure leaves a collection in an unknown state, it stops accepting writes and its write endpoints answer `503 unavailable` without a `Retry-After` header and with a message saying so; retrying does not help until the server is restarted. Restarting the server reopens it and recovers every acknowledged write.

## Collections

### Create: `PUT /v1/collections/{name}`

Names are 1 to 64 ASCII letters, digits, `_` or `-`. The body is the schema; it cannot be changed later.

```json
{
  "vector": {"dim": 384, "metric": "cosine", "index": "hnsw", "quantization": "none"},
  "text_fields": ["title", "body"],
  "analyzer": "english",
  "filterable": {"lang": "keyword", "year": "integer", "price": "float", "meta.public": "bool"}
}
```

| key | meaning | default |
|---|---|---|
| `vector` | omit (or `null`) for a text-only collection | none |
| `vector.dim` | dimensions, 1 to 65536 (required) | |
| `vector.metric` | `cosine`, `dot` or `l2` | `cosine` |
| `vector.index` | `"hnsw"`, `"flat"`, or `{"kind": "hnsw", "m": 16, "ef_construction": 200}` | `hnsw` (m 16, ef_construction 200) |
| `vector.quantization` | `none`, `sq8` (one byte per dimension) or `binary` (one bit) | `none` |
| `text_fields` | names of the full-text fields | `[]` |
| `analyzer` | `"default"` (lowercase only), `"english"` (accent folding, stop words, Porter stemming), or an object `{"fold_diacritics": bool, "english_stop_words": bool, "stemmer": "none" \| "porter_english", "max_token_bytes": 255}` | `default` |
| `filterable` | payload fields usable in filters, as `{"field": kind}` or `[{"name": "field", "kind": kind}]`; kinds are `keyword`, `integer`, `float`, `bool`; dotted names reach nested objects | none |
| `embedding` | the model that turns the documents' text into their vectors (below) | none |

A schema needs a vector field, at least one text field, or both.

**Embedding model.** With `embedding`, the collection computes the vector of every document written without one from its text, and searches can take text alone (`mode` in a search). The model runs inside the server; it is read from the models directory (`--models`, `MUNINN_MODELS`; see [Embeddings](https://kruskowski.github.io/muninn/concepts/embeddings.html)). `muninn model fetch NAME` downloads a known model there.

```json
{"text_fields": ["title", "body"], "embedding": {"model": "bge-small-en-v1.5", "fields": ["body"]}}
```

| key | meaning | default |
|---|---|---|
| `embedding.model` | a known model (`bge-small-en-v1.5`, `bge-small-en-v1.5-int8`, `bge-base-en-v1.5`, `all-MiniLM-L6-v2`; `muninn model list`) or the name of a directory under the models directory holding another BERT-family model exported to ONNX (`model.onnx`, `tokenizer.json`, `config.json`) | required |
| `embedding.fields` | text fields whose text is embedded, joined by line breaks | all text fields |
| `embedding.pooling` | `cls` or `mean` | the known model's; required for other models |
| `embedding.normalize` | scale vectors to length 1 | the known model's, else `true` |
| `embedding.max_tokens` | tokens per text; longer texts are cut | the known model's, else 512 |
| `embedding.query_prefix`, `embedding.document_prefix` | put in front of queries and documents before embedding | the known model's, else none |
| `embedding.sha256` | `{"model": ..., "tokenizer": ..., "config": ...}`: SHA-256 of `model.onnx`, `tokenizer.json` and `config.json` | the known model's; for other models read from the files when the collection is created (they must be there then) |

With a known model, `vector` may be left out (cosine, HNSW, the model's dimension) or given without `dim`; a `dim` that differs from the model's is refused. The collection records the three files' SHA-256 and refuses to embed with any other files (`503 unavailable`, naming the file and both hashes), so all its vectors come from one model. While the model is missing from the models directory, the collection serves everything else; writing a document without a vector and searching with `mode` `semantic` or `hybrid` answer `503 unavailable`, saying how to fetch it. Collections with an embedding model cannot be opened by muninn versions before 1.3. Responds `201 Created` with the collection description (below). `409 already_exists` if the name is taken.

### List: `GET /v1/collections`

`{"collections": ["docs", "notes"], "unavailable": {}}`: names sorted, and collections that could not be opened (see statistics above).

### Describe: `GET /v1/collections/{name}`

```json
{"name": "docs", "schema": {...every setting spelled out...}, "stats": {...as in /v1/stats...}}
```

The returned schema can be sent back to `PUT` to create an identical collection.

### Delete: `DELETE /v1/collections/{name}`

Removes the collection and its files: `{"name": "docs", "dropped": true}`.

## Documents

A document:

```json
{"id": "a1", "vector": [0.1, 0.2, 0.3], "text": {"title": "...", "body": "..."}, "payload": {"lang": "en", "year": 2024}}
```

- `id`: a string of at most 64 KiB or a non-negative integer up to 2^64 - 1. Numeric and string ids are separate: `7` and `"7"` are different documents.
- `vector`: required when the collection has a vector field, forbidden otherwise. In a collection with an embedding model it may be left out: muninn computes it from the document's text (the embedding's `fields`; a document without any of them is refused). A given vector is stored as it is.
- `text`: any of the declared text fields; others are rejected.
- `payload`: any JSON, stored and returned as is. Filters read the declared `filterable` fields from it.

Writing a document with an existing id replaces it.

### Upsert: `POST /v1/collections/{name}/documents`

```json
{"documents": [document, ...]}
```

The batch is all-or-nothing: if any document is invalid nothing is stored, and after a crash either the whole batch is there or none of it. When the call returns, the documents are searchable and as durable as `--durability` promises. Response: `{"count": 2, "took_us": 812}`.

### Bulk import: `POST /v1/collections/{name}/documents:bulk[?batch=N]`

Newline-delimited JSON: one document per line, blank lines ignored. Send it as `Content-Type: application/x-ndjson` (or `application/json`). The body is streamed, so its total size is unlimited; one line may not exceed `--bulk-line-limit` (1 MiB), and the client may not pause longer than `--bulk-idle-timeout`. At most `--max-bulk` imports run at once. Documents are stored in batches of `N` (default `--bulk-batch`, 1000; at most 100000), each all-or-nothing; reading, parsing (on all cores) and writing overlap. Response: `{"count": 50000, "batches": 50, "took_us": 1234567}`.

If a line is invalid, the request fails with an error naming the line, and the batches before it stay stored, as the message says: `line 1203: vector: expected a number, got "x" at line 1 column 30; the 1000 documents before it were stored` (or `nothing was stored`).

```sh
curl -sS -X POST -H 'Content-Type: application/x-ndjson' --data-binary @docs.jsonl \
  'http://127.0.0.1:7700/v1/collections/docs/documents:bulk'
```

### Write: `POST /v1/collections/{name}/documents:write`

Deletes some documents and writes others in one all-or-nothing batch:

```json
{"upserts": [document, ...], "deletes": ["a1", 7]}
```

Either part may be left out. The deletes come first, so an id in both lists ends up with its new document. If any document is invalid nothing happens, deletes included; a search sees all of the batch or none of it, and after a crash either all of it is there or none of it. Response: `{"upserts": 2, "deletes": 2, "deleted": 1, "took_us": 640}`: `upserts` and `deletes` count what was sent, `deleted` how many of the deleted ids named a document that existed (an id listed twice counts once). A batch with both parts is logged in a format that muninn 1.0 cannot read until the collection has been flushed (see the changelog).

### Delete: `DELETE /v1/collections/{name}/documents`

`{"ids": ["a1", 7]}`. Unknown ids are ignored; all-or-nothing like an upsert. Response: `{"count": 2, "deleted": 1, "took_us": 95}`: `count` is the number of ids received, `deleted` how many of them named a document that existed (an id listed twice counts once).

### Get: `GET /v1/collections/{name}/documents/{id}[?id_type=string|u64]`

Returns the document (`vector` is normalised for cosine collections; `payload` is left out when the document has none). A path segment made only of digits is a numeric id; add `?id_type=string` to fetch a string id such as `"12"`. `404 not_found` if there is no such document.

### List: `GET /v1/collections/{name}/documents[?limit=N&cursor=C]`

Pages through every live document in the order they were written (a replaced document at the place of its last write):

```json
{"documents": [document, ...], "next": "1.s.3.250.41", "took_us": 310}
```

Documents come as `GET .../documents/{id}` returns them. `limit` is 1 to 1000 (default 100). `next` is the cursor of the next page, `null` once there is no more; pass it as `cursor` to continue. Cursors are opaque text without characters that need escaping in a URL.

To list only documents whose payload matches a [filter](#filters), send the same as JSON to `POST /v1/collections/{name}/documents:scan`:

```json
{"filter": {"eq": {"lang": "en"}}, "limit": 100, "cursor": "1.s.3.250.41"}
```

Every key is optional (`{}` is the first page of everything). Use the same filter on every page.

Each page reads the collection as it is at that moment; nothing is held between pages, so a client may take as long as it likes or stop at any time. A cursor marks a position in write order: the next page holds the documents written after that position that are live now. So documents written or replaced after the previous page come later in the scan (a replaced one a second time, with its new content), and documents deleted in between do not come. A page never skips a document. But after background merging (or `compact`) merged the part of the collection the cursor points into, or after the server restarted, the scan restarts at the beginning of the merged part: documents of earlier pages may come again, up to the whole merged part, and after a compaction possibly the whole collection. Clients that must not see a document twice deduplicate by id. A cursor belongs to the collection it came from.

## Search: `POST /v1/collections/{name}/search`

```json
{
  "vector": [0.1, 0.2, 0.3],
  "text": "fast embedded database",
  "k": 10,
  "filter": {"and": [{"eq": {"lang": "en"}}, {"range": {"year": {"gte": 2020}}}]},
  "fusion": {"rrf": {"k": 60}},
  "with_payload": true,
  "fields": ["title", "body"],
  "boost": {"title": 4}
}
```

`vector` only is a nearest-neighbour search, `text` only a keyword (BM25) search, both a hybrid search. In a collection with an embedding model, `mode` searches `text` by meaning: `"semantic"` is a nearest-neighbour search with the embedding of `text` (the model's query prefix in front), `"hybrid"` a hybrid search with that embedding and the words of `text`, from one string.

| key | meaning | default |
|---|---|---|
| `vector` | query vector, same dimension as the collection | |
| `text` | query words; a document matches if it contains any of them | |
| `mode` | how `text` is searched without `vector`: `keyword`, `semantic` or `hybrid` (the last two need an embedding model) | `keyword` |
| `k` | number of results, 1 to 10000 | 10 |
| `filter` | payload filter (below) | none |
| `ids` | only these document ids, e.g. `[1, "a2"]` | all |
| `fusion` | hybrid only: `"rrf"`, `{"rrf": {"k": 60}}` (reciprocal-rank fusion) or `{"weighted": {"vector": 0.7, "text": 0.3}}` (weighted sum of min-max normalised scores) | `{"rrf": {"k": 60}}` |
| `with_payload` | include each hit's payload | `false` |
| `fields` | text fields to search (at least one); a document scores its best field | all |
| `boost` | multiplies each named field's BM25 score before the best field is chosen, e.g. `{"title": 4}`; weights above 0, at most 1000000; only fields the query searches | 1 for every field |
| `ef` | HNSW candidate-list size; larger is more accurate and slower | 64 |
| `rerank` | quantised candidates re-scored exactly | 4k (sq8), 16k (binary) |
| `candidates` | hybrid only: candidates per side before fusion | max(4k, 40) |

Response:

```json
{"hits": [
  {"id": "a1", "score": 0.0325, "vector_score": 0.91, "text_score": 7.2, "payload": {"lang": "en"}}
], "took_us": 412}
```

- `score`: higher is better. The vector similarity for vector searches (cosine: the cosine similarity; dot: the dot product; l2: minus the squared Euclidean distance), BM25 for text searches, the fused score for hybrid searches.
- `vector_score`, `text_score`: each side's score when that side found the document, else `null`.
- `payload`: only with `with_payload: true`.
- `took_us`: server time to parse the request and search, in microseconds.

Equal scores come back in the order the documents were written. Filters are applied during the search, so `k` hits come back whenever `k` documents match.

### Filters

```text
filter := {"eq":     {FIELD: VALUE}}
        | {"in":     {FIELD: [VALUE, ...]}}
        | {"range":  {FIELD: {"gt" | "gte" | "lt" | "lte": NUMBER, ...}}}
        | {"exists": FIELD}
        | {"and":    [filter, ...]}
        | {"or":     [filter, ...]}
        | {"not":    filter}
```

Fields must be declared `filterable` in the schema. A field holding a list matches when any element matches. A payload value of the wrong kind (text where a number is declared) counts as missing. `and []` matches everything, `or []` and `in []` match nothing.

## Maintenance

`POST /v1/collections/{name}/flush` writes the documents held in memory to an on-disk segment and shortens the write-ahead log. Not needed for durability; useful before a backup or to make the next start faster. Response: `{"took_us": 1520}`.

`POST /v1/collections/{name}/compact` flushes, then merges all segments into one, removing deleted and replaced documents for good. Searches and writes continue meanwhile. Response: `{"took_us": 250000}`.

## Backup: `POST /v1/backup`

Writes a consistent backup of the database (or of some collections) into a new directory on the server's machine, while searches and writes continue. The backup is a data directory: restore it with `muninn restore` or by starting a server on it (see [Backups and restore](https://kruskowski.github.io/muninn/operations/backups.html)).

Backups over HTTP are off unless the server runs with `--backup-dir DIR`; then every backup goes into a new directory inside `DIR`. Like every other endpoint, this one needs the API key when one is set; with an access file, the `admin` role on every collection it backs up (on all collections when `collections` is left out).

```json
{"path": "2026-11-28", "collections": ["docs"], "copy": false}
```

| key | meaning | default |
|---|---|---|
| `path` | the new directory: relative to `--backup-dir`, or an absolute path inside it (judged by its text before the file system is consulted). It must not exist or be an empty directory (an existing file: 409); `..`, NUL characters and drive or root parts below `--backup-dir` are refused (400), and so are symbolic links that lead out of `--backup-dir` (403) | required |
| `collections` | back up only these collections; naming one that does not exist (404) or could not be opened (500) fails the request | all |
| `copy` | copy segment files even where they could be hard-linked (hard links are instant and take no space, but share the disk, and the files themselves, with the database; see [Backups and restore](https://kruskowski.github.io/muninn/operations/backups.html#hard-links-read-this-before-you-touch-a-backup)) | `false` |
| `data_dir` | the data directory the caller means; if given and the server serves another one, the request fails with 400 and nothing is written (`muninn backup --data` sends it) | none |

The response comes when the backup is complete and on disk:

```json
{"path": "/backups/2026-11-28",
 "data_dir": "/srv/muninn",
 "collections": {"docs": {"last_lsn": 57, "checkpoint_lsn": 41, "segments": 3,
                          "files": 19, "linked": 15, "bytes": 52428800}},
 "skipped": {},
 "took_us": 81234}
```

- `last_lsn`: the last write in the backup. Every write acknowledged before the request arrived is included, and every batch is there entirely or not at all.
- `checkpoint_lsn`: writes up to here are in segments; the rest is replayed from the backup's log when it is opened.
- `files`, `linked`, `bytes`: files in the backup, how many of them are hard links, and their total size.
- `data_dir`: the data directory this server serves.
- `skipped`: collections that could not be opened when the server started, or were deleted while the backup ran, with the reason; they are not in the backup.

If the backup fails, or the server dies during it, the database is not affected and the directory holds a file named `INCOMPLETE`, which makes muninn refuse to open or restore it. Delete the directory and try again.

## MCP: `POST /mcp`

With `muninn serve --mcp` (or `MUNINN_MCP=1`), AI agents (Claude Code, Claude Desktop, other [Model Context Protocol](https://modelcontextprotocol.io) clients) use the database through tools at `/mcp`, MCP's Streamable HTTP transport. Without `--mcp` the endpoint does not exist (404). Setup for Claude Code and Claude Desktop: [AI agents (MCP)](https://kruskowski.github.io/muninn/operations/mcp.html). `muninn mcp` serves the same tools on standard input and output, over a data directory (`--data DIR`) or by forwarding to a server's `/mcp` (`--url URL`, with the HTTPS options of `muninn backup` and the key from `--api-key` or `MUNINN_API_KEY`).

`/mcp` sits behind the same guards as `/v1`: HTTPS, the `Host` and `Origin` checks (an `Origin` of another host gets 403), `Content-Type: application/json`, API keys, tokens and proxy identities, `--body-limit` and the other limits, and the audit log, which writes one more line per tool call (`method=MCP`, the tool, the collection, and the status the matching `/v1` request would have had), refused calls included (403 for a write tool the caller is not offered, 404 for an unknown tool). A request needs some role on some collection; each tool needs its role on the collection it names, and is refused like the HTTP API refuses (a collection the caller may not use is refused whether or not it exists).

Tools:

| tool | role | arguments |
|---|---|---|
| `list_collections` | `read` | none; lists the collections the caller may read, with schema, `documents`, `deleted_documents`, `segments` and `semantic_search` (whether the collection has an embedding model) |
| `search_text` | `read` | `collection`, `query`, optional `mode` (`hybrid`, `semantic` or `keyword`; default `hybrid` in a collection with an embedding model, else `keyword`, the only mode there), `k` (1 to 100, default 10), `filter`, `fields`, `boost`, `with_payload` (default true) |
| `search_vector` | `read` | `collection`, `vector`, optional `k`, `filter`, `ef`, `with_payload` |
| `find_similar` | `read` | `collection`, `id`, optional `k`, `filter`, `ef`, `with_payload`; searches with the stored document's vector, leaving the document out |
| `get_documents` | `read` | `collection`, `ids` (1 to 100), optional `with_vector` (default false); returns `documents` and the `missing` ids |
| `scan_documents` | `read` | `collection`, optional `filter`, `limit` (1 to 100, default 20), `cursor`, `with_vector`; returns `documents` and `next` |
| `upsert_documents` | `write` | `collection`, `documents` (as for `POST .../documents`; without vectors in a collection with an embedding model); all or nothing |
| `delete_documents` | `write` | `collection`, `ids`; returns `requested` and `deleted` |

Arguments are validated like the matching `/v1` requests (filters in the [filter language](#filters)). A tool's result is one text item holding compact JSON (search hits as `{"id", "score", "payload"}`, and `took_us`). A failure the caller can correct (an unknown collection, a bad filter or argument, a missing permission, a wrong vector dimension) is a tool result with `isError: true` and the text `<code>: <message>`, with the codes of [Errors](#errors).

The write tools are listed by `tools/list`, and may be called, only by callers with the `write` role on some collection, on a server whose database is not read-only, unless the server runs with `--mcp-read-only` (`MUNINN_MCP_READ_ONLY=1`) or the request sends `Muninn-Mcp-Read-Only: true` (`muninn mcp --url --read-only` does). For anyone else they do not exist: calling one is a JSON-RPC error.

Protocol versions: 2026-07-28, and 2025-11-25, 2025-06-18 and 2025-03-26.

- **2026-07-28** has no handshake. Every request carries `_meta` with `io.modelcontextprotocol/protocolVersion` and `io.modelcontextprotocol/clientCapabilities` in its params, and the headers `MCP-Protocol-Version` (equal to the version in `_meta`), `Mcp-Method` (equal to the method) and, for `tools/call`, `Mcp-Name` (equal to the tool's name, possibly as `=?base64?...?=`). Methods: `server/discover` (supported versions, capabilities, instructions), `tools/list`, `tools/call`. A header that is missing or disagrees with the body gets 400 with error `-32020`; an unsupported version 400 with `-32022` and `data.supported`; a missing `_meta` field 400 with `-32602`; an unknown method 404 with `-32601`. Results carry `resultType`, `_meta.io.modelcontextprotocol/serverInfo`, and for `server/discover` and `tools/list` `ttlMs` and `cacheScope` (`public` for `server/discover`; always `private` for `tools/list`, since the tools offered depend on the caller's role and on `Muninn-Mcp-Read-Only`).
- **2025-11-25, 2025-06-18, 2025-03-26** start with `initialize`, which answers with the requested version if it is one of these, else with 2025-11-25; then `notifications/initialized`, `ping`, `tools/list`, `tools/call`. Later requests send `MCP-Protocol-Version` with the negotiated version; a request without it is served as 2025-03-26, and one with a version the server does not support gets 400 with `-32022`. No session id is issued. Only 2025-03-26 allows batches (a JSON array of up to 100 messages; `initialize` may not be part of one). Each tool call of a batch counts against `--max-requests` like a request of its own: a batch with more tool calls than there are free request slots is refused as a whole with `503 unavailable` and `Retry-After: 1`, before any of it runs.

In every version, `Mcp-Method` and `Mcp-Name`, when sent, must equal the body's method and tool name (400 with `-32020` otherwise; a batch may carry neither), and `MCP-Protocol-Version`, `Mcp-Method`, `Mcp-Name` and `Muninn-Mcp-Read-Only` may each appear only once (400 with `-32020`), so that an intermediary that routes or authorizes by them sees what the server runs.

Every POST is answered with `application/json`: 200 with the response, or 202 without a body for notifications. `GET /mcp` and `DELETE /mcp` answer 405 (`Allow: POST`): there is no server-initiated event stream and no session. Malformed JSON gets 400 with `-32700`, a message that is not a valid request 400 with `-32600`; parameter errors and unknown tools are `-32602`.

With identity providers in the access file, `/mcp` is an OAuth 2.0 protected resource: `GET /.well-known/oauth-protected-resource` (also with the path of `/mcp` appended: `/.well-known/oauth-protected-resource/mcp`, and the path of `--mcp-public-url` if it has another; public, 404 for other paths and without identity providers) returns `{"resource": "<URL of /mcp>", "authorization_servers": [<issuers>], "bearer_methods_supported": ["header"], "resource_name": "muninn", "scopes_supported": [<scopes>]}` (RFC 9728; `scopes_supported` lists the `scopes` of the access file's `[[oidc]]` sections, left out if there are none), and a 401 on `/mcp` carries `WWW-Authenticate: Bearer resource_metadata="<URL of that document>"` (with `error="invalid_token"` before it for a token that is not valid, and `, scope="<scopes>"` after it when scopes are configured). The URL of `/mcp` is built from the scheme the server speaks and the request's `Host`; behind a reverse proxy, set it with `--mcp-public-url URL` (`MUNINN_MCP_PUBLIC_URL`).

## Metrics: `GET /metrics`

Prometheus metrics in the text exposition format (`text/plain; version=0.0.4`): requests by route, method and status code, a latency histogram per route, requests in flight, per-collection documents, segments, bytes on disk and in RAM, log size, flush and compaction counts and durations, failures, and backups. The list of metrics and suggested alerts are in [Monitoring](https://kruskowski.github.io/muninn/operations/monitoring.html).

The endpoint is guarded like every other: it needs `Authorization: Bearer <key>` when the server has an API key (with an access file, the `admin` role on all collections), and an allowed `Host`. With `per_principal = true` in the access file's `[metrics]`, it also counts requests per caller (`muninn_principal_requests_total`).

```sh
curl -sS http://127.0.0.1:7700/metrics
```

## Serving read-only

`muninn serve --read-only --data DIR` opens the database for reading only (`Database::open_read_only`): it changes nothing in `DIR`, so `DIR` may be a backup, a snapshot or on read-only storage, and several read-only servers (and other read-only programs, `muninn check` and offline backups) can have the same database open at once. Reads work as usual; every write (creating or deleting collections, writing or deleting documents, flush, compact, backup) is answered with `403 read_only` before its body is read. It keeps no writer out: another program (a `muninn serve`, `muninn import`, an indexer using the library) can open the same directory for writing while it runs, and before each request the server picks up what that writer wrote (`Database::refresh`; a few `stat` calls when nothing changed). Each request sees every collection in a consistent state, every write whole; collections the writer creates or drops appear and disappear. With `--block-writers` it works as before 1.3 instead: it serves what was on disk when it started (every write acknowledged before then, replayed from the write-ahead log; restart it to see newer writes), and while it has the database open, opening it for writing fails with "already open read-only by another process"; `--lock-timeout S` makes either side wait up to `S` seconds for the other to close, with fair turns. `muninn mcp --data DIR --read-only` behaves the same way, also with `--block-writers`.

## Keeping the database in RAM

`muninn serve --preload` reads every collection into RAM before the server starts listening (progress is logged), so the first searches are as fast as later ones; segments written later are read in too. `--lock-memory` also locks everything in RAM so it is never paged out (it implies `--preload`); it needs a memory-lock limit large enough for all segment files (`ulimit -l`, systemd `LimitMEMLOCK=`, Docker `--ulimit memlock=-1:-1`), else the server does not start and the error says how much it needs. Both work with `--read-only`, and neither changes what is written to disk. `GET /v1/stats` and `/metrics` show how much of each collection is in RAM. Details: [Keeping data in RAM](https://kruskowski.github.io/muninn/operations/memory.html).

## Shutdown

On Ctrl-C (SIGINT) or SIGTERM the server stops accepting connections, lets the requests in progress finish for up to `--shutdown-timeout` (30 s) and closes the connections still open after that. It then writes every collection's in-memory documents to disk (not when serving read-only) and closes the database. A second signal stops waiting for open requests at once (the data is still written to disk); a third exits immediately, which is safe because every acknowledged write is already in the write-ahead log.

## Example

```sh
muninn serve --data ./data &
J='Content-Type: application/json'
curl -sS -X PUT -H "$J" localhost:7700/v1/collections/docs \
  -d '{"vector": {"dim": 3}, "text_fields": ["title"], "filterable": {"lang": "keyword"}}'
curl -sS -X POST -H "$J" localhost:7700/v1/collections/docs/documents \
  -d '{"documents": [{"id": 1, "vector": [0.1, 0.2, 0.3], "text": {"title": "hello world"}, "payload": {"lang": "en"}}]}'
curl -sS -X POST -H "$J" localhost:7700/v1/collections/docs/search \
  -d '{"vector": [0.1, 0.2, 0.3], "text": "hello", "filter": {"eq": {"lang": "en"}}, "with_payload": true}'
```
