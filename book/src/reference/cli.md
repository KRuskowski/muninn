# Command-line reference

The `muninn` command runs the HTTP server or works on a data directory directly. This page is the output of `muninn --help` and `muninn <command> --help`; the guide's tests check that it matches the program.

```text
{{#include ../../samples/cli-help/muninn.txt}}
```

`import`, `search`, `stats` and `compact` open the data directory themselves, so they cannot run while a server (or another program) has the same directory open; they fail with an "already open" error. All commands exit with status 0 on success and 1 on an error (with the message on standard error), and 2 when the command line itself is wrong.

The options `--data`, `--durability`, `--sync-interval-ms`, `--memtable-max-docs` and `--no-auto-compact` are shared by every command; see [Configuration](configuration.md).

## muninn serve

```text
{{#include ../../samples/cli-help/serve.txt}}
```

See [Running the server](../operations/server.md).

## muninn import

```text
{{#include ../../samples/cli-help/import.txt}}
```

See [Getting started on the command line](../getting-started/cli.md#import-documents).

## muninn search

```text
{{#include ../../samples/cli-help/search.txt}}
```

The output is the same JSON as the HTTP search response. See [Getting started on the command line](../getting-started/cli.md#search).

## muninn stats

```text
{{#include ../../samples/cli-help/stats.txt}}
```

## muninn compact

```text
{{#include ../../samples/cli-help/compact.txt}}
```
