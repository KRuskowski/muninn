# Keeping data in RAM

muninn memory-maps its segment files: opening a collection is instant, and the operating system reads each part of a file the first time a search needs it and keeps it in its page cache while memory allows. That has two costs when latency matters:

- **The first searches after a start are slow.** Until the parts a search needs have been read once, every search waits for the disk. An HNSW search touches graph nodes and vectors all over the file, so the first searches can be many times slower than later ones.
- **Data can fall out of memory.** Under memory pressure (other programs, a large backup, a file copy) the OS drops cached pages, and searches that need them wait for the disk again. With a collection larger than memory, searches were about 1000 times slower in the 10-million-document test.

Two settings control this. Neither changes what is written to disk or when: durability is exactly the same with and without them.

Measured on a cloud server with one million 128-dimensional vectors (737 MB of files) after dropping them from the page cache: opened normally, the first searches took about 500 ms each and the first 1,000 took a minute together (median 15 ms, slowest 1.4 s). With preload, opening took 2.7 s instead of 0.7 s, and from the first search on every search took 0.07 to 0.2 ms, as fast as in a long-running process. The numbers, machine and how to repeat it are in `crates/muninn-bench/results/2026-11-29-preload/`.

## Preloading: fast from the first search

With preload on, opening the database reads every segment file of every collection into RAM before it returns (the server: before it starts listening). The reads run in parallel, several at a time. Segments written later by flushes and merges are read in as well.

| | |
|---|---|
| server | `muninn serve --preload` |
| Rust | `Options::default().preload(true)` |
| Python | `Database.open(path, preload=True)` |

Opening then takes about as long as reading the files from disk: in the measurement above 275 MB/s, so under 4 seconds per gigabyte. The server logs its progress for each collection, about once a second for large ones (the last line only with `--lock-memory`):

```text
INFO collection "docs": reading 3.6 GiB into RAM
INFO collection "docs": 41% read into RAM (1.5 GiB of 3.6 GiB, 2 s)
INFO collection "docs": 3.6 GiB read into RAM in 4.8 s
INFO 3.6 GiB locked in RAM
```

In Rust, `Options::preload_progress` receives the same reports.

Preloaded pages are still ordinary cache: the OS may drop them later under memory pressure. If the data does not fit into free memory, preloading only costs time, because reading the end of the data drops its beginning again.

## Locking: never paged out

With memory locking on, every segment file is read in as with preload and then locked in RAM (`mlock` on Linux, `VirtualLock` on Windows): the OS can no longer drop it, whatever else happens on the machine. Segments written later by flushes and merges are locked too, and the segments a merge replaces are unlocked and released once no search uses them any more.

| | |
|---|---|
| server | `muninn serve --lock-memory` |
| Rust | `Options::default().lock_memory(true)` |
| Python | `Database.open(path, lock_memory=True)` |

Locking implies preloading. Locked memory is taken from what the rest of the machine can use, so leave enough for the operating system, the memtables and index builds (see [Sizing memory and disk](sizing.md)).

### How much may be locked

On Linux a process may lock at most `RLIMIT_MEMLOCK` bytes. The default is small (8 MiB on current systems, 64 KiB on older ones and in some containers), so it nearly always has to be raised. If it is too small, opening fails and says by how much:

```text
error: resource limit: collection "docs" cannot be kept in RAM (lock_memory): its segment files need 3.6 GiB (3865470566 bytes) locked, 3.6 GiB (3865470566 bytes) together with what this process locked before. locking 3.1 GiB (3328599654 bytes) in RAM failed (Cannot allocate memory (os error 12)). The limit on memory the process may lock (RLIMIT_MEMLOCK) is 8.0 MiB (8388608 bytes), and it already has 0 bytes locked. Raise the limit (unlimited is simplest): ...
```

Plan for more than the data has today: the collections grow, and a merge keeps its input segments locked until its output is published, so the largest merge needs its size twice (an explicit `compact`: the whole collection twice). `unlimited` is simplest when the machine is dedicated to muninn. Ways to raise it:

- **Shell**: `ulimit -l unlimited` (or a size in KiB) before starting the program; raising it above the hard limit needs root.
- **systemd**: `LimitMEMLOCK=infinity` (or a size such as `16G`) in the service's `[Service]` section:

  ```ini
  [Service]
  User=muninn
  ExecStart=/usr/local/bin/muninn serve --data /var/lib/muninn --lock-memory
  LimitMEMLOCK=infinity
  EnvironmentFile=/etc/muninn/env
  TimeoutStopSec=40
  ```

- **Login sessions**: a line such as `muninn - memlock unlimited` in `/etc/security/limits.conf`.
- **Docker**: `docker run --ulimit memlock=-1:-1 ...`, or in Compose `ulimits: {memlock: -1}`; see [Docker](https://github.com/KRuskowski/muninn/blob/main/docs/DOCKER.md#keeping-the-database-in-ram).
- **Capability**: a process with the capability `CAP_IPC_LOCK` may lock without limit, for example after `setcap cap_ipc_lock+ep /usr/local/bin/muninn`, or with `AmbientCapabilities=CAP_IPC_LOCK` in a systemd unit. In containers an added capability (`--cap-add IPC_LOCK`) only takes effect for processes running as root, which the muninn image does not do; raise the limit with `--ulimit` there instead.

On Windows there is no limit to configure: muninn raises the process's working set by the size it locks. Locking fails, with an error saying so, only when Windows cannot provide that much physical memory.

### Enough memory to lock

Permission is not enough: locked memory must really be there. Before it locks a collection, muninn compares its size with the memory still available: on Linux `MemAvailable` (page cache counts as available) and the limit of the process's cgroup (`memory.max` in cgroup v2, `memory.limit_in_bytes` in v1, which is where a container's memory limit lives), on Windows the available physical memory. If locking would leave less than a twentieth of that free, opening fails with an error saying how much is needed and how much is available, instead of locking anyway and having the out-of-memory killer end muninn or another program.

### Growing data

Flushes and merges write new segments while the database is open, and each is locked when it is written. If one cannot be locked (the limit or the available memory is reached as the data grows), the collection keeps working with that segment unlocked, and the statistics show it: `locked_bytes` stays below `mapped_bytes`. muninn tries again about once a second, so a segment is locked as soon as there is room again, for example once a merge has released the segments it replaced (a merge needs its inputs and its output locked at the same time). Segments a merge replaced are unlocked by the collection's background thread, never by a search that happened to use them last.

## Watching it

`GET /v1/stats`, `muninn stats`, `Collection::stats` and Python's `stats()` report per collection:

| field | meaning |
|---|---|
| `mapped_bytes` | bytes of segment files the collection has mapped (memtables not included) |
| `resident_bytes` | how many of them are in RAM right now; searches that need the rest wait for the disk. On Linux the part in the page cache, on Windows the part in the server's working set. `null` where it is not measured (see below) or the OS did not say |
| `locked_bytes` | how many of them are locked in RAM (with `--lock-memory`) |

Measuring `resident_bytes` asks the operating system about every page of the files, about 0.3 ms per GiB on Linux. So it is measured by `GET /v1/stats`, `muninn stats`, `/metrics` and `stats()` (Rust and Python), but not by the cheap calls: `GET /v1/collections/{name}` and creating a collection report it as `null`, and `Collection::stats_without_residency` (Rust), `len(collection)` and `if collection:` (Python) skip it.

`/metrics` has the same as `muninn_collection_mapped_bytes`, `muninn_collection_resident_bytes` and `muninn_collection_locked_bytes`. Useful alerts:

| alert | expression |
|---|---|
| a collection is partly out of RAM | `muninn_collection_resident_bytes < 0.95 * muninn_collection_mapped_bytes` |
| a segment could not be locked (`--lock-memory`) | `muninn_collection_locked_bytes < muninn_collection_mapped_bytes` |
