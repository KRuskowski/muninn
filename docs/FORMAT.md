# muninn on-disk format

This document specifies every file muninn writes, precisely enough to write an independent reader. It is derived from the source code and is the format that muninn 1.x promises to keep reading (see `docs/COMPATIBILITY.md` for the promise itself). Where the code leaves something open, this document says so instead of guessing.

Every format listed here is covered by golden files: `tests/data/golden/<version>/` holds a small database written by that version, in every format, and `crates/muninn/tests/compat.rs` checks on every build that the current code still reads it, file by file and as a database. The generator is `crates/muninn/tests/golden/mod.rs`.

Conventions used throughout:

- All multi-byte integers and floats are **little-endian**. muninn refuses to compile on big-endian targets (`crates/muninn-core/src/lib.rs`), and arrays inside container sections are read in place as native-order slices (`Region::cast`), so the files are only meaningful as little-endian.
- `u8`, `u16`, `u32`, `u64`, `i64` are unsigned/signed integers of that width; `f32`, `f64` are IEEE 754 binary32/binary64.
- `varint` is unsigned LEB128: 7 bits per byte, low bits first, high bit set on every byte except the last.
- A *tag* is 8 bytes: an ASCII name of at most 8 bytes, padded with `0x00` (`muninn_core::container::tag`). Tags are compared as raw 8-byte strings. In this document, `"hnsw"` means the tag `68 6e 73 77 00 00 00 00`.
- `DocId` is a `u32`, dense from 0 within one segment. `u32::MAX` is never a valid `DocId`.

## Versions at a glance

| file | where | kind tag | constant | current version | oldest readable |
|---|---|---|---|---|---|
| WAL segment `wal/<lsn>.wal` | `crates/muninn-store/src/wal/format.rs` | magic `MUNWAL\0\x01` (not a container) | `muninn_store::wal::SEGMENT_VERSION` | 1 | 1 |
| WAL record payload | `crates/muninn/src/codec.rs` | format byte | (engine private) | 2 (only for combined writes; upserts and deletes alone stay 1) | 1 |
| stored record (inside `.docs`) | `crates/muninn/src/codec.rs` | format byte | (engine private) | 1 | 1 |
| manifest `MANIFEST-<gen>` | `crates/muninn-store/src/manifest.rs` | `"manifest"` | `muninn_store::MANIFEST_VERSION` | 1 | 1 |
| schema JSON (inside manifest) | `crates/muninn/src/schema.rs` | `"format"` key | (engine private) | 2 (only with an embedding model; other schemas stay 1) | 1 |
| tombstones `seg-<id>.<ver>.tomb` | `crates/muninn-store/src/tombstone.rs` | `"tomb"` | `muninn_store::TOMBSTONE_VERSION` | 1 | 1 |
| id map `seg-<id>.ids` | `crates/muninn-store/src/idmap.rs` | `"idmap"` | `muninn_store::IDMAP_VERSION` | 1 | 1 |
| stored records `seg-<id>.docs` | `crates/muninn-store/src/payload.rs` | `"payload"` | `muninn_store::PAYLOAD_VERSION` | 1 | 1 |
| flat vector index `seg-<id>.vec` | `crates/muninn-vector/src/flat.rs` | `"flat"` | `muninn_vector::FLAT_VERSION` | 2 | 1 |
| HNSW vector index `seg-<id>.vec` | `crates/muninn-vector/src/hnsw/mod.rs` | `"hnsw"` | `muninn_vector::HNSW_VERSION` | 3 | 1 |
| text index `seg-<id>.t<i>` | `crates/muninn-text/src/frozen.rs` | `"text"` | `muninn_text::TEXT_VERSION` (`TEXT_MIN_VERSION` = 1) | 2 | 1 |
| payload index `seg-<id>.pidx` | `crates/muninn-filter/src/write.rs` | `"pindex"` | `muninn_filter::PINDEX_VERSION` | 1 | 1 |
| `LOCK`, `DROPPED`, `WAL-DAMAGED` | see below | plain files | | n/a | n/a |

The versions in the "current" column are the ones muninn 1.0.0 writes. The older readable versions (flat 1, HNSW 1 and 2, text 1) were written only by development builds before 1.0.0; they are listed because the code still reads them.

Every reader treats a version **above** the newest it knows as a file from a newer muninn: it fails with `Error::Unsupported` and leaves the data as it is (it never skips, repairs or deletes such a file). A version below the oldest readable one, or any other unexpected value, is `Error::Corrupt`. For the manifest and WAL segments, where damage is handled by falling back or cutting the log, a version only counts as newer when the file's checksum is intact; see sections 3 and 4.

There is no database-level or collection-level version file. Versioning is per file only.

## Frozen for 1.x

Version detection relies on parts that never change within 1.x, so that every 1.x release can recognise a file from a later one:

- the container header (magic `MUNINN\0\x01` at bytes 0..8, kind tag at 8..16, `u32` version at 16..20), the footer (table offset, section count, CRC-32C at bytes 12..16, magic at 56..64), the section table entry layout and the CRC-32C variant and coverage (section 1);
- the WAL segment header: magic `MUNWAL\0\x01` at bytes 0..8, `u32` version at 8..12, header CRC-32C at 12..16 over bytes 0..12 and 16..32 (section 3);
- the first byte of every WAL record payload and of every stored record, which is its format;
- the manifest's container kind `"manifest"`, its single `json` section, and the `"format"` key of the schema JSON.

A change to any of these would make files of the new layout look damaged to older releases (which would then fall back or cut the log), so it can only come with a major release.

## 1. The container format

Every index, id map, payload, tombstone and manifest file is a container (`crates/muninn-core/src/container.rs`). WAL segments are not.

### Layout

```text
offset 0          header, 64 bytes
offset 64         section bytes, each section starting at a multiple of 64,
                  zero padding between sections
table_offset      section table: count entries of 24 bytes
file_len - 64     footer, 64 bytes
```

Header (64 bytes):

| offset | size | field |
|---|---|---|
| 0 | 8 | magic `MUNINN\0\x01` (`4d 55 4e 49 4e 4e 00 01`) |
| 8 | 8 | kind tag (what file this is) |
| 16 | 4 | `u32` format version of that kind |
| 20 | 44 | zero |

Section table entry (24 bytes), one per section, in the order sections were written:

| offset | size | field |
|---|---|---|
| 0 | 8 | section tag |
| 8 | 8 | `u64` absolute file offset of the section's first byte |
| 16 | 8 | `u64` section length in bytes (no padding included; may be 0) |

Footer (last 64 bytes of the file):

| offset | size | field |
|---|---|---|
| 0 | 8 | `u64` table_offset |
| 8 | 4 | `u32` section count |
| 12 | 4 | `u32` CRC-32C of every byte before the footer |
| 16 | 40 | zero |
| 56 | 8 | magic `MUNINN\0\x01` |

`ALIGN` is 64 (`crates/muninn-core/src/region.rs`). The writer pads with zeros to a multiple of 64 before every section and before the table, so `table_offset` is also a multiple of 64. The writer emits the sections in one streaming pass, then the table, then the footer; there are no back-patched fields.

### Checksum

CRC-32C (Castagnoli), reflected polynomial `0x82F63B78`, initial value `0xFFFFFFFF`, final XOR `0xFFFFFFFF` (the iSCSI / RFC 3720 variant; `crc32c("123456789") = 0xE3069283`). Implemented in `crates/muninn-core/src/crc32c.rs`. It covers bytes `0 .. file_len - 64`: header, all sections, all padding and the table. The footer itself is not covered.

The checksum is **not** verified on open (`Container::open`), because a large memory-mapped file would have to be read completely. It is verified on demand by `Container::verify_checksum`. In the engine, only manifests and tombstone files are verified on every read. Segment files (`.vec`, `.t<i>`, `.docs`, `.ids`, `.pidx`) are never checksum-verified by any engine code path; `TextIndex::verify_checksum` and `FrozenIndex::verify_checksum` exist as public API but the engine does not call them.

### Validation on open

`Container::open` rejects the file (as corrupt) unless:

1. `file_len >= 128`.
2. Bytes `0..8` and `file_len-8..file_len` both equal the magic.
3. Footer bytes `16..56` are all zero.
4. `table_offset + 24 * count == file_len - 64` (computed without overflow).
5. For every entry: `offset >= 64`, `offset + len <= table_offset` (no overflow), and `offset % 64 == 0`.
6. No two entries have the same tag.

Not checked on open: header bytes `20..64`, the zero padding between sections, whether sections overlap, and whether sections appear in increasing offset order. A reader that wants these guarantees must verify the checksum.

`Container::open_kind(kind, version)` additionally requires an exact kind and version match: a higher version is `Error::Unsupported` (a file from a newer muninn), a wrong kind or a lower version `Error::Corrupt`. Files whose reader accepts a range of versions use `Container::open` and check the kind and range themselves, with the same rule.

Arrays inside sections are read in place. A section viewed as `[T]` must have a length that is a multiple of `size_of::<T>()`; the 64-byte section alignment guarantees element alignment when the file is mapped at a page boundary. (`muninn-vector`'s `Slab::from_region` copies a misaligned section instead of failing; the other crates fail on misalignment.)

## 2. Directory layout

### Database

`crates/muninn/src/database.rs`:

```text
<db>/LOCK                                the lock: one writer or any number of readers (see LOCK below)
<db>/LOCK.turn                           turnstile for waiting openers (see LOCK below)
<db>/collections/<name>/                 one collection
<db>/collections/<name>.<pid>.<n>.creating/   collection being created
<db>/collections/.dropped-<name>-<pid>-<n>/   dropped collection set aside
```

Collection names are 1 to 64 bytes of ASCII letters, digits, `_` or `-`. On open, every directory under `collections/` with a valid name is opened as a collection, unless it contains a `DROPPED` file. Directories whose name is not valid are ignored, except that names starting with `.dropped-` or ending in `.creating` or `.dropped` are deleted (best effort). Nothing in the current code creates names ending in `.dropped`; that suffix is only recognised.

A collection is created atomically: its skeleton (first manifest and an empty WAL) is built in `<name>.<pid>.<n>.creating` and renamed to `<name>`, then `collections/` is fsynced (`Core::create_dir` in `crates/muninn/src/collection.rs`).

A dropped collection is renamed to `.dropped-<name>-<pid>-<n>` and deleted. If the rename is refused (Windows, files in use), an empty file `DROPPED` is written atomically into the collection directory; such a directory is never opened again and is deleted later, with `DROPPED` removed last.

### Collection

```text
<coll>/MANIFEST-<generation>             manifest, 20-digit zero-padded generation
<coll>/wal/<first_lsn>.wal               WAL segments, 20-digit zero-padded LSN
<coll>/wal/<first_lsn>.wal.discarded     segment set aside by recovery
<coll>/seg-<id>.vec                      vector index (flat or hnsw container)
<coll>/seg-<id>.t<i>                     text index of text field i (0-based)
<coll>/seg-<id>.docs                     stored records (payload container)
<coll>/seg-<id>.ids                      id map (idmap container)
<coll>/seg-<id>.pidx                     payload index (pindex container)
<coll>/seg-<id>.<version>.tomb           tombstones, version zero-padded to 10 digits
<coll>/WAL-DAMAGED                       marker: recovery found mid-log damage
<coll>/DROPPED                           marker: dropped collection (see above)
<coll>/<target>.<pid>.<n>.tmp            temporary file of an atomic write
```

`<id>` is the segment id formatted `{:010}` (at least 10 digits, zero padded), so `seg-0000000007.vec`. Segment ids are never reused.

The collection directory has no `LOCK` file in the engine: only the database root is locked. (The `muninn-store` crate documentation shows `<dir>/LOCK` inside a collection directory; that is what `DirLock` would produce if used per collection, but the engine does not do so.)

**Files are referenced by the manifest, not by name convention.** The manifest maps roles to file names (section 4). The names above are what the engine writes; a reader must open the file the manifest names for each role.

Which files a segment has (`crates/muninn/src/segment.rs`):

The engine knows exactly these roles; any other role in a manifest (or `vectors`, `pindex` or `text:<field>` where the schema has no such part) is `Error::Unsupported`, checked before garbage collection runs, so a file named by a newer muninn is never deleted.

| role key in manifest | file written | present when | container |
|---|---|---|---|
| `vectors` | `seg-<id>.vec` | schema has a vector field | `"flat"` or `"hnsw"`; the reader dispatches on the kind tag |
| `text:<field name>` | `seg-<id>.t<i>` | one per schema text field (`i` = position in `text_fields`) | `"text"` |
| `docs` | `seg-<id>.docs` | always | `"payload"` (stored records) |
| `ids` | `seg-<id>.ids` | always | `"idmap"` |
| `pindex` | `seg-<id>.pidx` | schema has at least one filterable field | `"pindex"` |
| (`tombstones` field) | `seg-<id>.<ver>.tomb` | the segment has persisted deletes | `"tomb"` |

### Atomic replacement and temporary files

Every file published under a final name (`crates/muninn-store/src/fs.rs`, `write_atomic_with`) is written to `<final name>.<pid>.<n>.tmp` in the same directory (created with `create_new`), flushed and `fsync`ed, renamed over the final name, and the directory is fsynced (directory fsync is a no-op on Windows; the rename uses `MoveFileExW` with `MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH` there). A file under its final name is therefore always complete. Files are never modified after publication, only deleted.

Garbage collection (`ManifestStore::gc`) deletes, in the collection directory only: `*.tmp` files not created by the current process; `MANIFEST-*` files other than the retained generations; `seg-*` files that no retained manifest names and whose segment id is below the current manifest's `next_segment_id`. On collection open, `seg-*` files whose leading digits parse to an id `>= next_segment_id` are deleted first (uncommitted output of an interrupted flush or merge).

### LOCK

`<db>/LOCK` (`crates/muninn-store/src/lock.rs`). The lock is the OS file lock on this file (`File::try_lock` / `try_lock_shared`: `flock` on Unix, `LockFileEx` on Windows), not the file's existence. A writer takes it exclusively, truncates it and writes its process id in decimal followed by `\n`; the content is diagnostic only and may be stale or empty. A read-only opener takes it shared and never writes it. A reader must not treat an existing `LOCK` file as a held lock.

`<db>/LOCK.turn` is the turnstile: always empty, only its OS lock matters. A writer that waits for the database (`Options::lock_timeout`) holds it exclusively while it retries `LOCK`; a read-only opener takes it shared only for the moment it takes `LOCK`, so readers that arrive while a writer waits queue behind the writer. Writers create it when it is missing; backups and restores (1.1 on) write both files empty into the copy. A read-only opener creates a missing `LOCK` or `LOCK.turn` empty if the directory can be written; if it cannot (read-only file system, permissions, sandbox), it goes without that file's lock. Without `LOCK` that excludes writers only as far as nobody can write the directory: where another user may (a service account, say), a writer could open the database beside such a reader, which then keeps reading the state it opened (nothing is damaged). Backups and restores from 1.1 on carry both files. Releases before 1.1 ignore `LOCK.turn`.

### WAL-DAMAGED and DROPPED

`WAL-DAMAGED` holds a human-readable UTF-8 message. While it exists, the collection refuses to open (`Error::Corrupt` with that message). It is written when WAL recovery set later segments aside, or cut the log below the manifest's checkpoint (section 3). Deleting it lets the collection open with the records that survived.

`DROPPED` is empty.

## 3. Write-ahead log

### Segment files

`crates/muninn-store/src/wal/mod.rs`, `crates/muninn-store/src/wal/format.rs`. The WAL of a collection is the directory `<coll>/wal/`. Each segment file is named `<first_lsn>.wal` with exactly 20 decimal digits (`{:020}`). Files not matching that pattern (including `*.wal.discarded`) are ignored. A matching name with LSN 0 or above `MAX_LSN = 2^62` makes the open fail.

LSNs start at 1; 0 means "nothing". A record's LSN is implicit: the segment's `first_lsn` plus the record's index in the file.

Segment header (32 bytes):

| offset | size | field |
|---|---|---|
| 0 | 8 | magic `MUNWAL\0\x01` |
| 8 | 4 | `u32` version, currently `SEGMENT_VERSION = 1` |
| 12 | 4 | `u32` CRC-32C (unmasked) of bytes `0..12` followed by bytes `16..32` |
| 16 | 8 | `u64` first_lsn, must equal the LSN in the file name |
| 24 | 8 | `u64` prev_lsn: last LSN of the log when this file was created |

`prev_lsn` is `first_lsn - 1` except when the log deliberately skips ahead (the engine passes `min_next_lsn = checkpoint + 1`, so LSNs keep increasing even if the WAL lost its tail); it lets recovery distinguish a deliberate jump from a lost segment.

Records follow the header back to back:

| offset | size | field |
|---|---|---|
| 0 | 4 | `u32` len: payload length, at most `MAX_RECORD_LEN = 2^30` |
| 4 | 4 | `u32` masked CRC-32C of the 4 `len` bytes followed by the payload |
| 8 | len | payload |

Mask (as in LevelDB): `mask(c) = rotate_right(c, 15) + 0xA282EAD8` (wrapping add). The mask makes a run of zero bytes (what a crash can leave past the end of an extended file) never parse as a valid empty record.

A segment is closed and a new one started when the next write would take it past `segment_size` (default 64 MiB; one write may exceed it). A new segment is created only after the previous one is fsynced (except in `NoSync` mode).

### Recovery

`Wal::recover(dir, opts, from, replay)`:

1. List segments sorted by `first_lsn`. Segments wholly below `from` (all but the last segment with `first_lsn <= from`) are not read at all.
2. For each remaining segment in order: decode the header. A header with the right magic and a matching CRC but a version above `SEGMENT_VERSION` was written by a newer muninn: recovery fails with `Error::Unsupported` before changing any file. Otherwise, if the header is unusable (short, bad magic, bad CRC, unknown version, or `first_lsn` differing from the name), the log is cut there and a fresh segment holding just a header takes the file's name (its name fixes `first_lsn`; `prev_lsn` = end of the log so far). A file no longer than a header (32 bytes) is a creation torn by a crash and holds no records: it is simply rewritten. A longer file holds records behind a damaged header: it is first renamed to `<name>.discarded` and listed in `Recovery::discarded`, never emptied, so the engine refuses the collection with `WAL-DAMAGED` instead of losing the records silently.
3. If the previous segment was read and this header's `prev_lsn` differs from the previous segment's last LSN, the log is cut at the end of the previous segment ("lost records").
4. Scan records. Each record must have a complete 8-byte header, `len <= 2^30`, a complete payload and a matching masked CRC; and its LSN must not exceed `MAX_LSN`. The first record that fails stops the scan; the file is truncated to the end of the last valid record and fsynced, and the log is cut there. Valid records with `lsn >= from` are passed to `replay`; records below `from` are still CRC-checked but not passed.
5. After a cut, every later segment is renamed to `<name>.discarded` and the directory is fsynced. The log is therefore always a gap-free prefix of what was written.
6. All remaining segments and the directory are fsynced. Appending continues in the last good segment, unless `min_next_lsn` is above the next LSN, in which case a new segment is created with `first_lsn = min_next_lsn` and `prev_lsn` = last LSN of the log.

A torn tail and a corrupt record in the middle of the last segment look identical to recovery: both are cut silently. Mid-log damage is detected only through its side effects: later segments being discarded, a `prev_lsn` mismatch, or (in the engine) a cut below the checkpoint.

The engine (`Core::open` in `crates/muninn/src/collection.rs`) calls `recover` with `from = wal_checkpoint_lsn + 1` and then:

- fails with `Error::Corrupt` (no marker) if the first segment read starts above `checkpoint + 1` and holds records (records after the checkpoint are missing);
- writes `WAL-DAMAGED` and fails if recovery discarded any segment, or truncated and the log now ends below the checkpoint;
- otherwise accepts the result. A replay callback error (for example a record that does not decode) aborts the open.

After a flush or merge commits, segments whose records are all below the oldest retained manifest's checkpoint are deleted (`Wal::truncate_before`).

### WAL record payload (formats 1 and 2)

`crates/muninn/src/codec.rs`. One `upsert`, `delete` or `write` call is one WAL record. Integers are `varint` unless stated otherwise.

```text
record  = format:u8 (=1)  op:u8  count:varint  entries
        | format:u8 (=2)  op:u8 (=3)  ndel:varint  ndel × id  ndocs:varint  ndocs × doc
op      = 1 upsert: count × doc
        | 2 delete: count × id
        | 3 write (format 2 only): the ids are deleted, then the docs upserted, as one batch
id      = 0x00 u64 (8 bytes, little-endian)
        | 0x01 len:varint bytes[len] (UTF-8)
doc     = id  dim:varint  f32[dim] (little-endian)  stored
stored  = nfields:varint  nfields × { field:varint  len:varint  bytes[len] (UTF-8) }
          plen:varint  payload[plen]
```

- `dim` must equal the schema's vector dimension, or 0 when the schema has no vector field. Vectors are logged as given by the user (not normalised).
- `field` is the index of the text field in the schema's `text_fields` array. A field index may appear at most once per document; an index outside the schema is an error.
- `payload` is compact JSON (`serde_json::to_writer`), or empty for a JSON `null` payload.
- The record must be consumed exactly; trailing bytes are an error. `count` larger than the record length is rejected before allocating.
- Writers limit string ids to 64 KiB (`MAX_ID_BYTES`), payload nesting to 100 levels, and vectors to finite components with squared norm at most `f32::MAX / 4`; the decoder does not re-check these limits.
- The decoder's varint reads at most 10 bytes and fails after that ("varint too long"). It does not reject a 10th byte with bits above bit 63 (they are silently dropped), unlike the text index's varint reader. Writers never produce such encodings.

Format 2 exists only for op 3 (`Collection::write` with both deletes and upserts); ops 1 and 2 are always written as format 1, so a log without combined writes is unchanged from releases that knew only format 1, and a log with one is refused by them as newer data. Ops 1 and 2 under format 2, or op 3 under format 1, are `Error::Corrupt`. The bytes of a format 2 record are pinned by the unit test `write_record_bytes_are_frozen` in `codec.rs`.

A format byte above 2 is `Error::Unsupported` (a record from a newer muninn; it aborts the open without changing the log, and from 1.1 on, when the open would delete leftover files first, the log is checked for such records before anything is deleted). Any other format byte or op is `Error::Corrupt`. `muninn check` reports both the same way.

### Stored record (format 1)

The `stored` part of a logged document, kept verbatim behind a one-byte format tag, is the document's stored record:

```text
stored_record = 0x01 stored
```

It is what the `.docs` file holds per document (section 6) and what `get` decodes. Trailing bytes are an error. A format byte above 1 is `Error::Unsupported` (reported when that document is read; records are not checked at open). A new stored record format must therefore come with a new `PAYLOAD_VERSION`, so that older versions refuse the segment when they open it.

## 4. Manifest

`crates/muninn-store/src/manifest.rs`. File name `MANIFEST-<generation>`, the generation written as 20 zero-padded digits; readers accept any non-empty all-digit suffix. Container kind `"manifest"`, version 1, exactly one section:

| tag | type | contents |
|---|---|---|
| `json` | UTF-8 bytes | the manifest as pretty-printed JSON |

The checksum is verified on every load, and the JSON's `generation` must equal the generation in the file name.

JSON object (field order as written). A key not listed here, at the top level or in a segment entry, makes the load fail with `Error::Unsupported`: the checksum is intact, so it was written by a newer muninn, and ignoring it would drop it at the next commit.

| key | type | meaning |
|---|---|---|
| `generation` | u64 | strictly increasing per commit |
| `schema` | object | the collection schema (below), opaque to the store |
| `segments` | array of segment entries | live segments, oldest first (this order is the document order used for tie-breaking) |
| `next_segment_id` | u64 | id of the next segment created; starts at 1 |
| `wal_checkpoint_lsn` | u64 | every WAL record at or below this LSN is reflected in `segments`; replay starts after it |

Segment entry:

| key | type | meaning |
|---|---|---|
| `id` | u64 | segment id, unique, below `next_segment_id` |
| `doc_count` | u64 | number of documents (live or deleted) in the segment; must be below `u32::MAX` |
| `files` | object role → file name | see the role table in section 2; names are plain file names relative to the collection directory |
| `tombstones` | string or null, optional | current tombstone file name |
| `meta` | any JSON, optional | engine metadata: `"vector_index"`: `"flat" \| "hnsw" \| "none"`, informational only; from 1.1 also `"first_lsn"` (u64): the first LSN of the memtable the segment was flushed from (for a merge, of its first input); every document of the segments before it in the manifest was written by a record below this LSN. Scan cursors use it (`crates/muninn/src/scan.rs`); it is absent from segments written by 1.0 (and from merges whose first input lacks it), and readers ignore keys they do not know |

Validation (`Manifest::validate`): unique segment ids, each below `next_segment_id`, and every referenced file name non-empty, not `.` or `..`, and free of `/`, `\` and NUL.

Example:

```json
{
  "generation": 7,
  "schema": { "format": 1, "vector": { "dim": 3, "metric": "cosine", "index": { "kind": "hnsw", "m": 16, "ef_construction": 200 }, "quantization": "none" }, "text_fields": ["title"], "analyzer": { "fold_diacritics": false, "english_stop_words": false, "stemmer": "none", "max_token_bytes": 255 }, "filterable": [{ "name": "lang", "kind": "keyword" }] },
  "segments": [
    { "id": 3, "doc_count": 1000, "files": { "docs": "seg-0000000003.docs", "ids": "seg-0000000003.ids", "pindex": "seg-0000000003.pidx", "text:title": "seg-0000000003.t0", "vectors": "seg-0000000003.vec" }, "tombstones": "seg-0000000003.0000000002.tomb", "meta": { "vector_index": "hnsw" } }
  ],
  "next_segment_id": 4,
  "wal_checkpoint_lsn": 5120
}
```

### Generations and fallback

`KEEP_MANIFESTS = 2`. Loading (`ManifestStore::open`) lists all `MANIFEST-*` files, newest generation first, and loads until it has two valid ones. A file that fails with `Error::Corrupt` (bad container, bad checksum, a version below 1, bad JSON, failed validation, generation mismatch) is skipped in favour of older ones. A manifest whose checksum is intact but whose version is above `MANIFEST_VERSION` is `Error::Unsupported` and aborts the load, like an I/O error: falling back to the older generation would let garbage collection delete the newer generation's files. The newest valid generation is current. If manifest files exist but none is valid, the open fails rather than presenting an empty collection.

Commits write generation `max seen on disk + 1` atomically and then delete manifests beyond the two newest. The engine commits every flush and merge twice (the second time unchanged) so that both retained generations describe the same state; the files and the WAL needed by the older retained generation are kept until then.

### Schema JSON (format 1)

`Schema::to_json` / `Schema::from_json` in `crates/muninn/src/schema.rs`. The canonical form, as written, spells out every key:

```json
{
  "format": 1,
  "vector": { "dim": 3, "metric": "cosine",
              "index": { "kind": "hnsw", "m": 16, "ef_construction": 200 },
              "quantization": "none" },
  "text_fields": ["title"],
  "analyzer": { "fold_diacritics": false, "english_stop_words": false,
                "stemmer": "none", "max_token_bytes": 255 },
  "filterable": [ { "name": "lang", "kind": "keyword" } ]
}
```

- `vector` is `null` when documents carry no vector. `dim` is 1..=65536. `metric` is `l2`, `dot` or `cosine`. `index.kind` is `flat` (no other keys) or `hnsw` with `m` in 2..=256 and `ef_construction >= 1`. `quantization` is `none`, `sq8` or `binary`.
- `text_fields`: names 1 to 255 bytes, unique. Their order defines the text field indexes used in WAL records, stored records and `.t<i>` file names.
- `analyzer.stemmer` is `none` or `porter_english` (custom stemmers cannot be stored). `max_token_bytes` is 1..=65535.
- `filterable[].kind` is `keyword`, `integer`, `float` or `bool`; names are 1 to 255 bytes, non-empty dot-separated keys, unique.
- A schema needs a vector field or at least one text field.

### Schema JSON (format 2)

Format 2 (from 1.3) is format 1 plus the key `embedding`, and is written only by schemas that have one; a schema without it is written as format 1, so releases before 1.3 still read it. Format 1 with `embedding`, or format 2 without it, is refused.

```json
"embedding": { "model": "bge-small-en-v1.5",
               "sha256": { "model": "828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35",
                           "tokenizer": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
                           "config": "094f8e891b932f2000c92cfc663bac4c62069f5d8af5b5278c4306aef3084750" },
               "fields": ["body"], "pooling": "cls", "normalize": true,
               "max_tokens": 512,
               "query_prefix": "Represent this sentence for searching relevant passages: ",
               "document_prefix": "" }
```

- `model`: 1 to 255 bytes without `/`, `\`, `:` or NUL, not `.` or `..` (a directory name under the models directory).
- `sha256`: the SHA-256 (64 lowercase hex digits each) of the model directory's `model.onnx` (`model`), `tokenizer.json` (`tokenizer`) and `config.json` (`config`); required in a stored schema. For a known model they must equal the published hashes.
- `fields`: text fields of the schema, unique, non-empty (written out in full; the default when creating is all text fields). Their texts are joined with `\n`, `document_prefix` in front.
- `pooling`: `cls` or `mean`. `max_tokens`: 2..=8192 (and at most what a known model reads). Prefixes at most 4096 bytes.
- The schema needs a vector field and at least one text field; for a known model `vector.dim` must equal the model's dimension.

The embedding settings change no other file: vectors computed from text are logged and stored exactly like given ones.

When read from a manifest (`Schema::from_stored`), `"format": 1` or `2` must be present; a higher format is `Error::Unsupported`. Other keys may be omitted and take defaults (`vector` none, empty arrays, default analyzer, `index` HNSW m=16/ef_construction=200, `quantization` none), but **unknown keys at any level are rejected**, and any other problem is reported as `Error::Corrupt`. A new schema setting therefore needs a new schema format, so that older versions refuse it with `Unsupported` rather than calling it damage.

## 5. Tombstones

`crates/muninn-store/src/tombstone.rs`. Name `seg-<id>.<version>.tomb`, both numbers zero padded to at least 10 digits. Each persist writes a new file with `version + 1` (starting at 1); the manifest names the current one, older versions become garbage. Container kind `"tomb"`, version 1. The checksum is verified on every read.

| tag | type | length | meaning |
|---|---|---|---|
| `meta` | `u64[4]` | 32 bytes | segment id, version, capacity (bits), count of set bits |
| `words` | `u64[]` | `ceil(capacity / 64)` words | bitset: doc `d` deleted iff bit `d % 64` of word `d / 64` is set |

Invariants checked by the reader: `meta` has exactly 4 entries; capacity `<= u32::MAX`; `words` has exactly `ceil(capacity / 64)` entries; after clearing bits at or above capacity, the popcount equals `meta[3]`. The engine also requires `meta[0]` to equal the segment id and capacity `<= doc_count` of the segment; documents at or above capacity are not deleted. The engine writes capacity = the segment's `doc_count`. `latest_tombstones` (repair helper, not used on normal open) additionally requires the version in the name to equal `meta[1]`.

## 6. Stored records (`.docs`, payload container)

`crates/muninn-store/src/payload.rs`. Container kind `"payload"`, version 1. Sections (in write order):

| tag | type | length | meaning |
|---|---|---|---|
| `data` | bytes | sum of record lengths | every record, concatenated in doc order |
| `offsets` | `u64[]` | `docs + 1` | doc `d` is `data[offsets[d] .. offsets[d+1]]` |

Invariants checked on open: `offsets` is non-empty, `offsets[0] == 0`, and the last offset equals the length of `data`. Monotonicity is not checked on open; a lookup whose range is reversed or out of bounds fails with `Error::Corrupt`. The number of documents is `len(offsets) - 1` and must equal the manifest's `doc_count`.

The store treats records as opaque bytes (an empty record means "none stored"). In the engine every record is a stored record (section 3): `0x01`, the text fields, then the compact JSON payload. Records are not compressed.

## 7. Id map (`.ids`)

`crates/muninn-store/src/idmap.rs`, hashes in `crates/muninn-store/src/hash.rs`. Container kind `"idmap"`, version 1. Maps each doc of the segment to its external id (forward) and each live external id to its doc (reverse). External ids are either `u64` or UTF-8 strings.

Let `n` = docs, `n_u64` / `n_str` = docs with numeric / string ids, `k_u64` / `k_str` = live numeric / string ids in the reverse tables. Sections, in write order:

| tag | type | length | present when | meaning |
|---|---|---|---|---|
| `meta` | `u64[8]` | 8 | always | `n`, `k_u64`, `k_str`, `u64_cap`, `str_cap`, hash seed, 0, 0 |
| `fwd_u64` | `u64[]` | `n` | `n_u64 > 0` | numeric id of each doc; 0 for docs with a string id |
| `str_off` | `u64[]` | `n + 1` | `n_str > 0` | byte offsets into `str_data`; doc `d`'s string is `str_data[str_off[d] .. str_off[d+1]]` (empty range for numeric docs) |
| `str_data` | bytes | | `n_str > 0` | string ids, concatenated in doc order |
| `is_str` | `u64[]` | `ceil(n / 64)` | `n_u64 > 0 and n_str > 0` | bit `d` set = doc `d` has a string id |
| `u64_tab` | `u64[]` | `2 * u64_cap` | `u64_cap > 0` | slots `(key, doc)`; doc `u64::MAX` = empty slot (key then 0) |
| `str_tab` | `u32[]` | `2 * str_cap` | `str_cap > 0` | slots `(fingerprint, doc)`; doc `u32::MAX` = empty slot |

A doc's id kind: when only `fwd_u64` is present all ids are numeric, when only `str_off` is present all are strings, when both are present `is_str` decides. Every doc is in the forward arrays (so deleted docs still name their id); only live ids are in the tables.

Table capacity for `k` keys: 0 if `k == 0`, else the smallest power of two `>= ceil(4k / 3)` (load factor at most 3/4). The reader recomputes it from `k_u64` / `k_str` and requires the stored value to match.

Hashing (part of the format; changing it requires a version bump), with `K = 0x9E3779B97F4A7C15` and all arithmetic wrapping:

```text
fmix64(x):  x ^= x >> 33; x *= 0xFF51AFD7ED558CCD; x ^= x >> 33;
            x *= 0xC4CEB9FE1A85EC53; return x ^ (x >> 33)
hash_u64(x, seed)   = fmix64(x ^ seed)
hash_bytes(b, seed):
  h = seed ^ (len(b) * K)
  for each full 8-byte chunk w (little-endian u64): h = rotl((h ^ w) * K, 31)
  if bytes remain: w = remainder zero-padded to 8 bytes (little-endian u64)
                   h = rotl((h ^ w) * K, 31)
  return fmix64(h)
```

Lookup is linear probing from slot `hash & (cap - 1)`, stepping `+1` modulo `cap`, stopping at an empty slot (and after at most `cap` probes). For numeric ids a slot matches when `key` equals the id and `doc < n`. For string ids, with `h = hash_bytes(id, seed)`, a slot matches when its fingerprint equals `h >> 32` (high 32 bits) and the doc's stored string equals the id. The writer inserts keys in doc order, so identical maps with the same seed give identical files. The seed is random per file.

Invariants checked on open: `meta` has 8 entries; `n < u32::MAX`; `k_u64 <= n`, `k_str <= n`, `k_u64 + k_str <= n`; capacities match; each present section has exactly the length above; `n > 0` requires at least one forward array; `str_data` is present when `str_off` is. String offsets and UTF-8 are checked lazily on lookup.

## 8. Vector indexes (`.vec`)

### Shared conventions

`crates/muninn-vector/src/meta.rs`. Both kinds start with a `meta` section of `u64` fields. A reader requires at least the documented number of fields and ignores extra trailing fields. Counts and sizes must be `<= u32::MAX`.

| code | metric (`muninn_core::Metric`) | | code | quantisation | | code | HNSW filter strategy |
|---|---|---|---|---|---|---|---|
| 0 | L2 | | 0 | none | | 0 | auto |
| 1 | Dot | | 1 | SQ8 | | 1 | graph |
| 2 | Cosine | | 2 | binary | | 2 | exact |

Stored vectors are full-precision `f32`, row-major, `dim` per row. For the cosine metric they are stored normalised to unit length (normalised once at insert). No half-precision vectors are stored on disk.

### Flat index (`"flat"`, versions 1 and 2)

`crates/muninn-vector/src/flat.rs`. Sections:

| tag | type | length | meaning |
|---|---|---|---|
| `meta` | `u64[5]` | >= 40 bytes | dim, metric code, n, quantisation code, trained_on |
| `vectors` | `f32[]` | `n * dim` | vector of doc `d` at row `d` |
| quantisation sections | | | present when the quantisation code is not 0, see below |

`trained_on` is the number of vectors the codes were last trained on (informational, drives retraining). The flat index allows `dim == 0`; the engine schema does not.

Version 1 vs 2: version 2 adds the SQ8 sections `qexact` and `qcoarse`. The reader does not decide this by the version number: it accepts versions 1 and 2 alike and treats SQ8 sections as legacy whenever `qcoarse` is absent (see quantisation below).

### HNSW index (`"hnsw"`, versions 1, 2 and 3)

`crates/muninn-vector/src/hnsw/mod.rs`, `graph.rs`, `order.rs`. Let `n` = nodes, `M = m`, `M0 = 2 * m`, `NONE = u32::MAX`. Sections in write order:

| tag | type | length | since | meaning |
|---|---|---|---|---|
| `meta` | `u64[12]` | >= 96 bytes | v1 | dim, metric code, n, m, ef_construction, ef_search, seed, quantisation code, filter strategy code, entry, max_level, trained_on |
| `vectors` | `f32[]` | `n * dim` | v1 | vectors in **internal (node) order** |
| `levels` | `u8[]` | `n` | v1 | top level of each node (0 = level 0 only) |
| `l0` | `u32[]` | `n * (1 + M0)` | v1 | level-0 adjacency, fixed-width records |
| `upoff` | `u32[]` | `n` | v1 | offset in `upper` of the node's level-1 record, or `NONE` |
| `upper` | `u32[]` | | v1 | upper-level records |
| `prot` | `u32[]` | `n` or 0 | v2 | per node, the parent whose level-0 edge to it is protected (`NONE` for the root) |
| `ext` | `u32[]` | `n` or 0 | v3 | `ext[internal] = external id` |
| `int` | `u32[]` | `n` or 0 | v3 | `int[external] = internal node` |
| quantisation sections | | | | when the quantisation code is not 0, in internal order |

Adjacency records: node `i`'s level-0 record is at `l0[i * (1 + M0)]`: `[count, slot_0 .. slot_{M0-1}]`, the first `count` slots being neighbour node numbers. For `1 <= l <= levels[i]`, node `i`'s level-`l` record is at `upper[upoff[i] + (l - 1) * (1 + M)]`: `[count, slot_0 .. slot_{M-1}]`. Nodes with `levels[i] == 0` have `upoff[i] == NONE`. Unused slots are written as 0 after a renumbering and are otherwise unspecified; readers must use `count`. Neighbour ids are internal node numbers.

Node order (v3): a bulk build into an empty index renumbers nodes breadth-first over level 0 from the entry point and stores the maps `ext` and `int`. Both empty means internal = external. Nodes inserted later get equal internal and external ids (appended to both maps). `vectors`, all graph arrays, `prot`, the entry point and the quantisation codes are in internal order; callers see external ids (the engine's `DocId`s): the vector of external id `e` is row `int[e]`, a result node `i` is reported as `ext[i]`.

Differences between versions:

- v1: no `prot`, `ext`, `int`. The protected tree is built on the first insert after opening.
- v2: adds `prot`. (The meaning of `prot` was refined during development within version 2; since `prot` is re-validated before the first insert into an opened index, any content is safe.)
- v3: adds `ext` and `int`. The writer always writes `prot`, `ext` and `int`, possibly empty.
- SQ8 `qexact` / `qcoarse` were added later **without** an HNSW version bump: version 3 files exist with and without them. As for flat files, the reader decides by the presence of `qcoarse`.

The reader accepts any version in `1..=3` and treats absent `prot` / `ext` / `int` as empty regardless of the version number.

Invariants checked on open:

- `m` in 2..=256, `ef_construction >= 1`, `dim != 0`, all codes valid.
- `len(vectors) == n * dim`, `len(levels) == n`, `len(upoff) == n`, `len(l0) == n * (1 + M0)`, `len(prot)` is `n` or 0, `len(ext) == len(int)` and each is `n` or 0.
- `ext` / `int` are inverse permutations of `0..n`: `int[ext[i]] == i` for every `i` (with equal lengths this implies both are permutations). One O(n) pass; failure is `Error::Corrupt`.
- If `n == 0`: `entry == NONE` (4294967295). Otherwise `entry < n`, `max_level <= 30` (`MAX_LEVEL`) and `levels[entry] == max_level`.

Not checked on open: neighbour ids, counts and upper offsets. Search clamps counts to the record width, treats out-of-range offsets as empty lists and skips neighbour ids `>= n`. Before the first insert into an opened index, everything is repaired once (bad levels or offsets drop a node's upper levels, counts are clamped, bad ids removed) and `prot` is validated (parents whose edge is missing are cleared).

`levels` are a deterministic function of `seed`, the node's id and `m` (`level_for` in `hnsw/build.rs`), so the seed must be preserved for later inserts to produce the same levels; a reader that only searches does not need it.

### Quantisation sections

`crates/muninn-vector/src/quant.rs`. Shared by flat and HNSW files; `n` and `dim` come from `meta`.

SQ8 (code 1):

| tag | type | length | meaning |
|---|---|---|---|
| `qmin` | `f32[]` | `dim` | per-dimension minimum `m_i` (finite) |
| `qstep` | `f32[]` | `dim` | per-dimension step `d_i` (0 for a constant dimension) |
| `qcodes` | `u8[]` | `n * dim`, or 0 if coarse | codes, row-major |
| `qsq` | `f32[]` | `n` if metric is L2 and not coarse, else 0 | per vector `sum_i (d_i * c_i)^2` |
| `qexact` | `u64[]` | 0 or `ceil(n / 64)` | bit `j` set = vector `j` is scored at full precision instead of from its codes; empty = none |
| `qcoarse` | `u64[1]` | 1 | 0 or 1; 1 = codes cannot resolve the data, every vector is scored at full precision and no codes are stored |

Code of value `x` in dimension `i`: `clamp(round((x - m_i) / d_i), 0, 255)` if `d_i > 0`, else 0. It decodes to `m_i + d_i * c`. Ranges are fitted on clipped quantiles of a hashed sample (`fit_sq8`); the fitting procedure is not part of the format, only the stored `qmin`/`qstep` are.

Reader invariants: `qmin` and `qstep` have `dim` entries; `qcodes`, `qsq`, `qexact` have the lengths above; `qexact` has no bit set at or above `n`; `qcoarse` is exactly `[0]` or `[1]`. `qmin`, `qstep`, `qcodes` and `qsq` are mandatory; `qexact` and `qcoarse` are optional.

Legacy SQ8 (no `qcoarse`, written before range fitting): accepted with `qexact` treated as empty if absent and `coarse = false`. At open the ranges are checked against the stored vectors and, if they fail, the codes are retrained in memory (the file is not rewritten; the next merge writes the new form).

Binary (code 2):

| tag | type | length | meaning |
|---|---|---|---|
| `qmean` | `f32[]` | `dim` | per-dimension mean |
| `qscale` | `f32[]` | `dim` | per-dimension `E|x_i - mean_i|`; a code bit decodes to `mean_i ± scale_i` |
| `qbits` | `u64[]` | `n * ceil(dim / 64)` | per vector `ceil(dim / 64)` words; bit `i` (word `i / 64`, bit `i % 64`) set iff `x_i > mean_i` |

## 9. Text index (`.t<i>`, `"text"`, versions 1 and 2)

`crates/muninn-text/src/frozen.rs`, `postings.rs`, `bitpack.rs`, `impacts.rs`, `norm.rs`, `varint.rs`, `analyzer.rs`. `TEXT_MIN_VERSION = 1`, `TEXT_VERSION = 2`. Sections in write order:

| tag | type | length | meaning |
|---|---|---|---|
| `norms` | `u8[]` | `num_docs` | quantised length of each doc id (0 for absent docs) |
| `doclens` | `u32[]` | `num_docs` | exact length in tokens; `u32::MAX` = absent (no document with this id) |
| `postings` | bytes | | each term's posting data in term order, then 8 zero bytes once at the end |
| `skips` | `SkipRec[]` (32 bytes each) | `num_skips` | skip records of every multi-block term, in term order |
| `dict` | bytes | | front-coded term dictionary, blocks of 16 terms |
| `dictidx` | `u64[]` | `3 * ceil(num_terms / 16)` | per dictionary block: dict offset, postings offset, first skip index |
| `meta` | bytes | 40 + analyzer config | counts and analyzer settings |

`num_docs` is the id space of the index (the number of doc ids covered by `norms` and `doclens`). The engine requires it to be at most the segment's `doc_count`; ids at or above it have no document in this field. Text indexes written by a merge cover the whole segment.

`meta`:

| offset | size | field |
|---|---|---|
| 0 | 4 | `u32` num_docs |
| 4 | 4 | `u32` 0 (reserved, not checked) |
| 8 | 8 | `u64` doc_count (documents present; `<= num_docs`) |
| 16 | 8 | `u64` total_doc_len (sum of exact lengths) |
| 24 | 8 | `u64` num_terms |
| 32 | 8 | `u64` num_skips |
| 40 | 8 + L | analyzer config |

Analyzer config (`encode_config`), which must consume `meta` exactly:

| offset | size | field |
|---|---|---|
| 0 | 1 | fold_diacritics, 0 or 1 |
| 1 | 1 | english_stop_words, 0 or 1 |
| 2 | 1 | stemmer: 0 none, 1 Porter English, 2 custom |
| 3 | 1 | 0 (reserved, not checked) |
| 4 | 2 | `u16` max_token_bytes, nonzero |
| 6 | 2 | `u16` L, length of the custom stemmer name; must be 0 for stemmer 0 and 1, `>= 1` for 2 |
| 8 | L | custom stemmer name, UTF-8 |

The engine opens text indexes with the schema's analyzer and requires the stored config to equal it exactly. Only the settings are recorded; the tokenisation rules, Unicode tables, stop-word list and stemmer algorithm themselves are not versioned in the file.

### Dictionary

Terms are the analysed tokens as UTF-8 bytes, sorted bytewise, unique. Term `t` (0-based) is in dictionary block `t / 16`. Within a block:

```text
first entry:  len:varint  bytes[len]
later entry:  shared_prefix:varint  suffix_len:varint  suffix[suffix_len]
then, every entry:  df:varint  data_len:varint
then, if df <= 128 (single block):  last_doc:varint  n:u8  n × (tf:u16, norm:u8)
```

`df >= 1`. For a single-block term the entry carries the block's impacts inline (`n <= 6`, each `tf >= 1`) and the term has no skip record. A term's postings start at `dictidx[block].postings_offset` plus the sum of `data_len` of the earlier entries in the block, relative to the start of the `postings` section; its first skip record index is `dictidx[block].first_skip` plus the sum of `ceil(df / 128)` over the earlier multi-block entries in the block.

`dictidx` invariants checked on open: dict offsets non-decreasing and `< len(dict)`; postings offsets non-decreasing and `<= len(postings)`; skip indexes non-decreasing and `<= num_skips`. Also `len(norms) == num_docs`, `len(doclens) == 4 * num_docs`, `len(skips) == 32 * num_skips`, `doc_count <= num_docs`. Term order within the dictionary, the consistency of `num_skips` with the terms, and the contents of posting blocks are checked lazily (posting blocks as they are decoded; a bad block makes the search fail with `Error::Corrupt`).

### Skip records and impacts

`SkipRec` (32 bytes, `repr(C)`): `u32 last_doc`, `u32 offset` (byte offset of the block from the start of the term's posting data), `u32 impacts[6]`.

An impact is `tf | (norm << 16)` with `tf` in 1..=65535 (`0xFFFF` means "65535 or more") and `norm` the one-byte length (below); 0 marks an unused slot. The impacts of a block are the Pareto frontier of its `(tf, norm)` pairs (no point has both a higher tf and a smaller norm than another), capped at 6 points by merging neighbours into `(larger tf, smaller norm)`; they bound the BM25 contribution of any document in the block for any corpus statistics.

### Posting blocks

A term's postings are split into blocks of 128 documents; every block except the last holds exactly 128. Block `b` of a term holds `128` documents if it is not the last, else `df - 128 * (nblocks - 1)`. A block:

```text
doc_bits:u8  tf_bits:u8  (each 0..=32)
doc deltas packed at doc_bits
(tf - 1)   packed at tf_bits
```

The doc deltas of block 0 start from 0 (the first delta is the first doc id itself and may be 0); those of block `b > 0` start from the previous block's `last_doc`, so every delta except the very first of the term is at least 1. Docs are strictly increasing. The last doc of the block must equal its skip record's (or, for single-block terms, the dictionary entry's) `last_doc` and be `< num_docs`.

Two bit layouts (`crates/muninn-text/src/bitpack.rs`):

- **Plain**: `n` values of width `w` back to back, value `i` occupying bits `i*w .. i*w + w` of a little-endian bit stream (bit `k` is bit `k % 8` of byte `k / 8`). Length `ceil(n * w / 8)` bytes.
- **Lanes** (exactly 128 values): four interleaved lanes. Value `i` is the `(i / 4)`-th value of lane `i % 4`. Each lane is a little-endian stream of `u32` words, values packed LSB first at width `w` and allowed to straddle two words; word `k` of lane `l` is the `(4k + l)`-th `u32` of the output. Length `16 * w` bytes, the same as plain for 128 values.

Version 1 vs 2: this is the only difference. Version 1 uses the plain layout for every block. Version 2 uses the lanes layout for every full block (128 documents, including a term's last block when `df` is a multiple of 128) and the plain layout for a partial block. The doc deltas and the tfs of one block use the same layout. Merging always writes version 2.

The 8 zero bytes at the end of `postings` give the plain decoder (which reads one unaligned `u64` per value) slack inside the section.

### Document lengths

`norm.rs`, Lucene `SmallFloat.intToByte4` style: lengths below 24 are stored exactly; larger lengths `L` (saturated at `i32::MAX`) store `24 + int4(L - 24)` where `int4(i)` keeps the 4 most significant bits: with `b = bit length of i`, `int4(i) = i` if `b < 4`, else `((i >> (b - 4)) & 7) | ((b - 3) << 3)`. Decoding is the inverse and rounds down. BM25 always scores with the decoded length; the exact lengths in `doclens` are for corpus statistics and merging.

### DELETED

`DELETED = u32::MAX` (`muninn_text::DELETED`) is a marker in the doc maps passed to `TextIndex::merge`; it is never stored in a file. Deleted documents are not marked in text index files: a segment's text index keeps them until a merge drops them, and deletes live in the tombstone file.

## 10. Payload index (`.pidx`, `"pindex"`, version 1)

`crates/muninn-filter/src/write.rs` (`PINDEX_KIND`, `PINDEX_VERSION`), `frozen.rs`, `schema.rs`, `value.rs`. Indexes the schema's filterable payload fields so filters evaluate to bitsets. `doc_count` below is the index's id space (one past the largest doc id; `<= u32::MAX`).

Per field `i` (in schema order), sections are tagged by a kind letter and `i` as four lowercase hex digits, e.g. `P002a` for field 42 (`field_tag`):

| tag | type | present for | meaning |
|---|---|---|---|
| `P<hex>` | `u32[]` | every field | posting storage: the exists set first, then each keyword term's postings in term order, or the bool false and true postings |
| `T<hex>` | bytes | keyword | term bytes concatenated in sorted order |
| `O<hex>` | `u64[]` | keyword | `term_count + 1` offsets into `T`; term `t` is `T[O[t] .. O[t+1]]` |
| `D<hex>` | `u64[]` | keyword | `2 * term_count`: posting descriptor of each term |
| `V<hex>` | `i64[]` or `f64[]` | integer / float | every (value, doc) entry's value, ascending |
| `I<hex>` | `u32[]` | integer / float | the doc of each entry, parallel to `V` |

Then three global sections:

| tag | type | length | meaning |
|---|---|---|---|
| `fields` | `u64[]` | `12 * field_count` | one 12-word record per field (below) |
| `names` | bytes | | field names, UTF-8, concatenated |
| `meta` | `u64[]` | 4 (reader needs >= 2) | doc_count, field_count, 0, 0 |

Field record (12 `u64`):

| word | meaning |
|---|---|
| 0 | type code: 1 keyword, 2 integer, 3 float, 4 bool |
| 1, 2 | name offset and length in `names` |
| 3, 4 | posting descriptor of the exists set (docs with at least one value of the field's type) |
| 5, 6 | bool: descriptor of docs with value `false`; else 0 |
| 7, 8 | bool: descriptor of docs with value `true`; else 0 |
| 9 | keyword: term count; integer/float: entry count; bool: 0 |
| 10, 11 | 0 (unused, not checked) |

A posting descriptor is two `u64`: `(off | flag << 63, count)`. `count` is the number of documents. Without the flag, the posting is a sorted, duplicate-free list of `count` `u32` doc ids at `P[off .. off + count]`. With the flag, it is a bitset of `2 * ceil(doc_count / 64)` `u32` words at `P[off ..]`, where doc `d` is bit `d & 31` of word `d >> 5` (equivalently, pairs of `u32` form little-endian `u64` words); `off` is even (the writer inserts one zero `u32` of padding when needed). The writer chooses the bitset when `count * 32 > doc_count`, but a reader must honour the flag, not recompute the choice.

Values:

- Keyword terms are the JSON string values as UTF-8 bytes, sorted bytewise, unique.
- Integer entries hold JSON numbers that are whole and fit in `i64`. Float entries hold finite JSON numbers as `f64`, with `-0.0` folded to `0.0`; NaN never occurs. Entries are sorted by `(value, doc)` and unique; a multi-valued field gives a doc several entries. Float order is IEEE total order, which for these values equals numeric order.
- Arrays along a field's path are flattened. A value of the wrong type is ignored for that document.

Invariants checked on open: `meta` has at least 2 entries and `doc_count <= u32::MAX`; `len(fields) == 12 * field_count`; every type code valid; every name in bounds, valid UTF-8, and the names form a valid filter schema (non-empty dot-separated keys, unique, at most 4096 fields); every descriptor (exists, terms, bools) is in bounds of its `P` section with `count <= doc_count` and bitset offsets even; keyword `O` has `term_count + 1` entries starting at 0 and ending at `len(T)`, terms strictly increasing; `D` has `2 * term_count` entries; numeric `V` and `I` both have `entry count` entries. Not checked: that id lists are sorted and below `doc_count` (out-of-range ids are ignored when setting bits), that numeric values are sorted (unsorted values give wrong range results), or that `I` ids are below `doc_count`.

The engine requires the file's field list (names and types, in order) to equal the schema's filterable fields, and `doc_count <= ` the segment's `doc_count`.

`DELETED = u32::MAX` (`muninn_filter::DELETED`) is a merge remap marker only; it is never stored.

## How format changes are made

The rules for changing a format within 1.x are in `docs/COMPATIBILITY.md`. What the code does:

- Every container file carries a kind tag and a `u32` version in its header. Each crate owns its constants (`FLAT_VERSION`, `HNSW_VERSION`, `TEXT_VERSION`/`TEXT_MIN_VERSION`, `IDMAP_VERSION`, `PAYLOAD_VERSION`, `TOMBSTONE_VERSION`, `MANIFEST_VERSION`, `PINDEX_VERSION`). Non-container encodings carry their own version: the WAL segment header `version` (`SEGMENT_VERSION`), the WAL record and stored record format bytes, and the schema JSON `format` key.
- Writers always write the current version. Readers either require an exact version (`Container::open_kind`: manifest, tomb, idmap, payload, pindex) or accept a range (flat `1..=2`, HNSW `1..=3`, text `TEXT_MIN_VERSION..=TEXT_VERSION`). A higher version than the reader knows is `Error::Unsupported` everywhere, and never handled like damage.
- Old versions are read by treating sections added later as optional: HNSW `prot` (v2) and `ext`/`int` (v3) default to empty, SQ8 `qexact`/`qcoarse` default to "none marked" and "legacy". Old text files differ only in the block layout, selected by `container.version() >= 2`.
- Old data is upgraded lazily, never in place: a v1 HNSW graph gets its protected tree on the first insert, legacy SQ8 ranges are checked (and retrained in memory) at open, and any merge rewrites inputs in the current version (text merge writes v2; a reused HNSW graph is written as v3). Files are immutable, so an old file stays old until compaction replaces it.

Caveats visible in the code:

- Optional sections are detected by presence, not by version, in the flat and HNSW readers, so the version number does not fully identify the layout (HNSW v3 exists with and without `qexact`/`qcoarse`). Within 1.x, a new section is introduced with a version bump.
- Schema JSON and manifest JSON reject unknown keys, and the engine rejects unknown segment file roles (all as `Error::Unsupported`), so additions there are refused by older versions instead of being dropped at their next commit and garbage collection. A 1.x version that adds one should still bump the version it belongs to, so the error names the format.
- The text index records the analyzer settings but not the analysis itself (tokenisation rules, Unicode tables, stop words, stemmer). Changing what an existing setting does would silently mismatch existing indexes, so it needs a new setting value or a new text format version.
