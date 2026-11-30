# Operating muninn

The operations guide is part of the user guide (sources in `book/src/operations/`, every sample in it tested by `scripts/check-docs.sh`):

- [Backups and restore](https://kruskowski.github.io/muninn/operations/backups.html): online backups of a running database (`muninn backup`, `POST /v1/backup`, `Database::backup_to`), read-only offline backups, restoring (`muninn restore`), and verifying data on disk (`muninn check`).
- [Monitoring](https://kruskowski.github.io/muninn/operations/monitoring.html): the Prometheus endpoint `GET /metrics`, every metric it reports, and suggested alerts.
- [HTTPS and client certificates](https://kruskowski.github.io/muninn/operations/tls.html): `--tls-cert` / `--tls-key`, certificate renewal without a restart (file changes and SIGHUP), mutual TLS with `--tls-client-ca`, HTTPS for `muninn backup --server`, Docker and reverse proxies.
- [Keeping data in RAM](https://kruskowski.github.io/muninn/operations/memory.html): `--preload` so the first searches after a start are fast, `--lock-memory` so data is never paged out, the memory-lock limit (`ulimit -l`, systemd `LimitMEMLOCK=`, Docker `--ulimit memlock=`, `CAP_IPC_LOCK`), and how much of each collection is in RAM.
- [Running the server](https://kruskowski.github.io/muninn/operations/server.html), [The data directory](https://kruskowski.github.io/muninn/operations/data-directory.html), [Sizing memory and disk](https://kruskowski.github.io/muninn/operations/sizing.html) and [Upgrading](https://kruskowski.github.io/muninn/operations/upgrading.html).

Endpoint details are in [API.md](API.md); how backups stay consistent while the database runs is in [ARCHITECTURE.md](ARCHITECTURE.md) (engine implementation: backup and integrity check).
