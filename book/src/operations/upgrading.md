# Upgrading

> **To be completed with the 1.0.0 release.** The exact compatibility promise for 1.x (which versions read which files, and how the public API may evolve) is being written in [#31](https://github.com/KRuskowski/muninn/issues/31).

## Procedure

1. [Back up](backups.md) the data directory.
2. Stop the server cleanly (Ctrl-C or SIGTERM), or close the database in your program.
3. Replace the `muninn` binary (or the Docker image tag, or update the `muninn-db` dependency and rebuild).
4. Start it again on the same data directory.

A newer version opens files written by older versions. Some versions write parts of a collection in a newer format when they flush or merge; after that, an older version may no longer open those files. Keep the backup until you are sure you will not go back.

## Rust API

muninn follows semantic versioning: within 1.x, code written against an earlier 1.x version keeps compiling. The error type `muninn::Error` may gain new kinds in later versions, so code that matches on it needs a catch-all arm:

```rust,ignore
{{#include ../../../crates/muninn/examples/quickstart.rs:open}}
```

This is the [quick start](../getting-started/rust.md)'s code; the last arm, `Err(e) => return Err(e)`, catches every other kind of error.
