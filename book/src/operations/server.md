# Running the server

```sh
{{#include ../../samples/http/00-serve.sh}}
```

The server serves one database directory over HTTP/1.1 with JSON. It runs until it receives Ctrl-C (SIGINT) or SIGTERM. Every option is listed in the [command-line reference](../reference/cli.md#muninn-serve), and every endpoint in the [HTTP API reference](../reference/http-api.md).

## Who can reach it

The server has no user accounts or permissions: whoever can send it requests can read and change everything. It is therefore designed for the machine it runs on, and listens on `127.0.0.1` by default.

Out of the box it also defends against web pages: any page open in a browser on the same machine could otherwise make the browser send requests to `127.0.0.1`. The server only accepts bodies declared as `Content-Type: application/json` (which browsers send to another site only after a permission check this server never grants), and refuses requests whose `Host` or `Origin` header names a host it does not know, which defeats DNS rebinding. Allowed host names are `localhost`, `127.0.0.1`, `[::1]` and the host given in `--addr`.

```sh
{{#include ../../samples/security/03-no-content-type.sh}}
```

```json
{{#include ../../samples/security/03-no-content-type.out}}
```

## Requiring an API key

Set an API key, and every request except `GET /v1/health` must carry it in an `Authorization: Bearer` header. Pass the key in the environment variable `MUNINN_API_KEY` rather than with `--api-key`: command lines are visible to other users of the machine.

```sh
{{#include ../../samples/security/00-serve.sh}}
```

```sh
{{#include ../../samples/security/01-no-key.sh}}
```

```json
{{#include ../../samples/security/01-no-key.out}}
```

```sh
{{#include ../../samples/security/02-key.sh}}
```

```json
{{#include ../../samples/security/02-key.out}}
```

## Access from other machines

Without further settings the server speaks plain HTTP, which anyone on the network path can read, API key included. To reach it from other machines:

- **Encrypt the traffic**: either let the server do it (`--tls-cert` and `--tls-key`, see [HTTPS and client certificates](tls.md)), or keep it on `127.0.0.1` and put a reverse proxy (nginx, Caddy, Traefik and the like) in front of it that provides TLS and authentication. With a proxy, add the host name clients use with `--allowed-host NAME`, or make the proxy send `Host: localhost`.
- **Authenticate clients**: with an API key, or with client certificates (`--tls-client-ca`), which only lets machines holding a certificate from your own CA connect at all.
- **And in any case**, open the port only to trusted hosts with a firewall, listen on the right interface (`--addr 0.0.0.0:7700` for all; the server refuses to listen on anything but a loopback address without an API key or client certificates, unless you pass `--insecure-no-auth`, or `MUNINN_INSECURE_NO_AUTH=1`, for a port protected in another way), and allow the host names clients use with `--allowed-host` (repeatable, or comma-separated in the environment variable `MUNINN_ALLOWED_HOSTS`, which the flag replaces; IPv6 addresses in brackets, e.g. `[fd00::1]`). `--allowed-host '*'` turns the host check off; only do that together with an API key (not with client certificates alone), as the server warns at startup. Without an API key, `*` accepts any `Host` but no `Origin` of another site: a request from a web page (which carries `Origin`) must then come from one of the explicitly allowed host names.

## Limits

The server protects itself from clients that hold resources or send too much. Requests beyond a limit are refused with a clear error; `503` answers carry `Retry-After: 1`, meaning "retry in a second".

| option | default | limits |
|---|---|---|
| `--body-limit` | 16 MiB | size of one request body (bulk imports excepted) |
| `--bulk-line-limit` | 1 MiB | one line of a bulk import |
| `--max-body-in-flight` | 64 MiB | request bodies held in memory at once, over all requests |
| `--max-connections` | 512 | open connections; more are closed at once |
| `--max-requests` | 256 | requests being processed at once |
| `--max-bulk` | 2 | bulk imports at once |
| `--header-timeout` | 10 s | time to send request headers; also how long an idle connection stays open, and the time to complete a TLS handshake |
| `--body-timeout` | 60 s | time to send a request body |
| `--bulk-idle-timeout` | 30 s | longest pause within a bulk import |

Sizes take units: `1048576`, `512KiB`, `16MiB`, `1GiB`.

## Stopping

On Ctrl-C or SIGTERM the server stops accepting connections, lets requests in progress finish for up to `--shutdown-timeout` (30 s), closes the connections still open, then writes every collection's in-memory documents to disk and closes the database. A second signal stops waiting for requests at once (the data is still written to disk); a third exits immediately. That is safe too: every confirmed write is already in the write-ahead log and is recovered at the next start.

When running under systemd, Docker or Kubernetes, give the service at least `--shutdown-timeout` plus a few seconds to stop before it is killed (`TimeoutStopSec`, `docker stop -t`, `terminationGracePeriodSeconds`).

## Logs

Logs go to standard error. `--log-level` chooses how much: `error`, `warn`, `info` (default: startup, shutdown and errors) or `debug` (also every request). At startup, collections that could not be opened are logged as errors with the reason; the server still serves the others.

## Running it as a service

Run it under a service manager that restarts it on failure, as an unprivileged user that owns the data directory. Pass the API key through the environment from a file only that user and root can read (with systemd, `EnvironmentFile=`), and allow the server `--shutdown-timeout` plus a few seconds to stop (with systemd, `TimeoutStopSec=`), so it can write everything to disk before it is killed.

## Fast from the first request

`--preload` reads every collection into RAM before the server starts listening, so the first searches do not wait for the disk; `--lock-memory` also locks it there, so it is never paged out. Locking needs a raised memory-lock limit, with systemd `LimitMEMLOCK=infinity` in the `[Service]` section, with Docker `--ulimit memlock=-1:-1`; without it the server does not start and says how much it needs. Details and a complete unit file are in [Keeping data in RAM](memory.md).
