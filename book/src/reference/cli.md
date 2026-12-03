# Command-line reference

The `muninn` command runs the HTTP server or works on a data directory directly. This page is the output of `muninn --help` and `muninn <command> --help`; the guide's tests check that it matches the program.

```text
{{#include ../../samples/cli-help/muninn.txt}}
```

`import`, `search`, `stats`, `compact`, `restore` and `check` open the data directory themselves, so they cannot run while a server (or another program) has the same directory open for writing; they fail with an "already open" error (`--lock-timeout S` waits up to `S` seconds instead). `check` runs while programs have the directory open read-only (`muninn serve --read-only`). `backup` asks the running server instead; `auth` makes keys for the server's access file and checks such files. All commands exit with status 0 on success and 1 on an error (with the message on standard error), and 2 when the command line itself is wrong; `check` exits with 1 when it finds problems and 2 when it cannot run.

The options `--data`, `--durability`, `--sync-interval-ms`, `--memtable-max-docs`, `--no-auto-compact` and `--lock-timeout` are shared by `serve`, `import`, `search`, `stats` and `compact`; see [Configuration](configuration.md).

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

## muninn backup

```text
{{#include ../../samples/cli-help/backup.txt}}
```

See [Backups and restore](../operations/backups.md).

## muninn restore

```text
{{#include ../../samples/cli-help/restore.txt}}
```

See [Restoring](../operations/backups.md#restoring).

## muninn check

```text
{{#include ../../samples/cli-help/check.txt}}
```

See [Checking data on disk](../operations/backups.md#checking-data-on-disk).

## muninn auth

```text
{{#include ../../samples/cli-help/auth.txt}}
```

See [Users, roles and single sign-on](../operations/auth.md).

### muninn auth new-key

```text
{{#include ../../samples/cli-help/auth.new-key.txt}}
```

### muninn auth hash-key

```text
{{#include ../../samples/cli-help/auth.hash-key.txt}}
```

### muninn auth check

```text
{{#include ../../samples/cli-help/auth.check.txt}}
```

## muninn mcp

```text
{{#include ../../samples/cli-help/mcp.txt}}
```

See [AI agents (MCP)](../operations/mcp.md).
