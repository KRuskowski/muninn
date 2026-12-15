# Running muninn in Docker

Every release publishes the muninn server as a Docker image for Linux on x86-64 and ARM64, on GitHub's registry and on Docker Hub (the same image under two names; the examples below use the first):

```sh
docker pull ghcr.io/kruskowski/muninn:1.0.1
docker pull kruskowski/muninn:1.0.1
```

| tag | meaning |
|---|---|
| `X.Y.Z` | exactly this release, e.g. `1.0.0` |
| `X.Y` | the newest patch release of `X.Y` |
| `latest` | the newest release |
| `X.Y.Z-rc.N` | a release candidate, for testing; never `latest` |

## Quick start

```sh
export MUNINN_API_KEY=$(openssl rand -hex 32)   # keep it somewhere safe
docker run -d --name muninn \
  -p 127.0.0.1:7700:7700 \
  -v muninn-data:/data \
  -e MUNINN_API_KEY \
  ghcr.io/kruskowski/muninn:1.0.1

curl http://localhost:7700/v1/health
curl -H "Authorization: Bearer $MUNINN_API_KEY" http://localhost:7700/v1/collections
```

`-e MUNINN_API_KEY` without a value passes the variable on from your shell, so the key does not appear on the command line.

The server keeps its data in the volume `muninn-data`, so it survives removing and upgrading the container. Everything about the HTTP API is in [API.md](API.md).

## What is in the image

- The `muninn` command and nothing else: the base is [distroless](https://github.com/GoogleContainerTools/distroless) (Debian 13 C runtime and CA certificates, no shell or package manager), about 13 MB compressed.
- It runs as the unprivileged user 65532 (`nonroot`), never as root.
- `/data` is a volume, owned by that user, where the database lives.
- The server listens on port 7700 on all interfaces of the container.
- The default command is `muninn serve --data /data --addr 0.0.0.0:7700`. Because that address is not a loopback address, the server only starts with an API key (`MUNINN_API_KEY`) or an access file (`MUNINN_AUTH_CONFIG`); without one it exits with an error saying so. To run without a key on a port that is protected in another way, set `MUNINN_INSECURE_NO_AUTH=1`.
- Optional features stay off unless you turn them on: for example, backups over HTTP need `--backup-dir`.

## Settings

| environment variable | effect |
|---|---|
| `MUNINN_API_KEY` | required by the default command: every request except `GET /v1/health` must carry `Authorization: Bearer <key>`. |
| `MUNINN_AUTH_CONFIG` | an access file inside the container (mount it, e.g. `-v /etc/muninn/access.toml:/etc/muninn/access.toml:ro -e MUNINN_AUTH_CONFIG=/etc/muninn/access.toml`): API keys with roles and collections, single sign-on with an identity provider's tokens, trusted proxy headers, audit log; it counts as an API key for the default command. Mount the directory instead of the file if your tool replaces the file on edit, so the server sees new versions. See [Users, roles and single sign-on](https://kruskowski.github.io/muninn/operations/auth.html). |
| `MUNINN_INSECURE_NO_AUTH` | `1` starts the server without an API key. Anyone who can reach the port can then read and change all data, so only use it when something else (a private network, a reverse proxy with authentication) protects the port. |
| `MUNINN_ALLOWED_HOSTS` | comma-separated host names clients may use to reach the server, in addition to `localhost`, `127.0.0.1` and `::1` (see below); IPv6 addresses in brackets, e.g. `[fd00::1]`. `--allowed-host` on the command line replaces it. `*` accepts any name; only use it together with an API key (not with client certificates alone). Unless every request needs a key or token (an API key, or an access file without a `[proxy]`), requests from web pages of other sites (carrying an `Origin` header) are refused even with `*`. |
| `MUNINN_TLS_CERT`, `MUNINN_TLS_KEY` | serve HTTPS with this certificate (full chain) and private key, PEM files mounted into the container (see [HTTPS](#https)). |
| `MUNINN_TLS_CLIENT_CA` | require client certificates signed by a CA in this PEM file (mutual TLS). Then the server also starts without an API key. |
| `MUNINN_MODELS` | where collections with an embedding model find it; `/models` in the image (which ships the ONNX Runtime library the models run on, in `/usr/local/lib`, with Microsoft's licence in `/usr/share/doc/onnxruntime`). Mount a volume there and fetch a model into it once: `docker run --rm -v muninn-models:/models kruskowski/muninn model fetch bge-small-en-v1.5`, then start the server with `-v muninn-models:/models` too. See [Embeddings](https://kruskowski.github.io/muninn/concepts/embeddings.html). |
| `MUNINN_ISA` | limits which processor features vector comparisons use (`scalar`, `avx2`, `avx512`, `neon`), for troubleshooting. |

Any other option of `muninn serve` (see `muninn serve --help` or [API.md](API.md)) is set by giving the whole command after the image name:

```sh
docker run -d -p 127.0.0.1:7700:7700 -v muninn-data:/data -e MUNINN_API_KEY \
  ghcr.io/kruskowski/muninn:1.0.1 \
  serve --data /data --addr 0.0.0.0:7700 --durability batch --body-limit 64MiB
```

## Host names: why a request can get 403

To protect against malicious web pages, the server only answers requests addressed to a host name it knows (the `Host` header); others get `403 forbidden`. `localhost`, `127.0.0.1` and `::1` always work, so with the port published as above, `curl http://localhost:7700` from the same machine needs no setting. Add every other name clients use with `MUNINN_ALLOWED_HOSTS`:

- **Other containers** reach the server under its container or service name: with Docker Compose, a service called `muninn` needs `MUNINN_ALLOWED_HOSTS=muninn`.
- **Other machines** use the machine's name or IP address, e.g. `MUNINN_ALLOWED_HOSTS=search.example.com,10.0.0.5`. Also set an API key, and encrypt the traffic: serve [HTTPS](#https), or put a reverse proxy with TLS in front.
- **A reverse proxy** passes on the name the client used (or its own upstream name, depending on its configuration); allow that name.
- **Kubernetes** health checks address the pod IP. Send a known name instead:

  ```yaml
  livenessProbe:
    httpGet:
      path: /v1/health
      port: 7700
      httpHeaders:
        - name: Host
          value: localhost
  ```

  and add the Service name (e.g. `muninn`, `muninn.default.svc`) to `MUNINN_ALLOWED_HOSTS`.

## HTTPS

From version 1.2 on, the server encrypts its traffic itself when it gets a certificate and key. Mount them read-only and name them in the environment:

```sh
docker run -d --name muninn \
  -p 7700:7700 \
  -v muninn-data:/data \
  -v /etc/muninn/tls:/tls:ro \
  -e MUNINN_TLS_CERT=/tls/cert.pem -e MUNINN_TLS_KEY=/tls/key.pem \
  -e MUNINN_API_KEY -e MUNINN_ALLOWED_HOSTS=search.example.com \
  ghcr.io/kruskowski/muninn:1.2

curl https://search.example.com:7700/v1/health
```

- The server runs as user 65532, which must be able to read both files (for example: owner root, group 65532, mode `0640`).
- The certificate file holds the full chain (server certificate first, then intermediates); the key must not have a passphrase.
- Renewed certificates are picked up within 5 seconds of the files changing, without a restart; `docker kill --signal HUP muninn` applies them at once. A broken renewal is logged and the previous certificate stays in use.
- With `MUNINN_TLS_CLIENT_CA=/tls/clients-ca.pem` the server only accepts clients that present a certificate signed by that CA.
- In Kubernetes, mount the certificate's Secret (for example one made by cert-manager) as a volume and set `MUNINN_TLS_CERT=/tls/tls.crt`, `MUNINN_TLS_KEY=/tls/tls.key`; updates of the Secret are picked up the same way. Set `scheme: HTTPS` on HTTP probes (the kubelet does not verify the certificate); with client certificates required, use a `tcpSocket` probe instead.

Everything else (making certificates, ACME, client certificates, reverse proxies) is in [HTTPS and client certificates](https://kruskowski.github.io/muninn/operations/tls.html).

## Docker Compose

```yaml
services:
  muninn:
    image: ghcr.io/kruskowski/muninn:1.0
    ports:
      - "127.0.0.1:7700:7700"
    volumes:
      - muninn-data:/data
    environment:
      MUNINN_API_KEY: ${MUNINN_API_KEY:?set MUNINN_API_KEY}
      MUNINN_ALLOWED_HOSTS: muninn
    stop_grace_period: 60s
volumes:
  muninn-data:
```

## Keeping the database in RAM

`--preload` reads every collection into RAM before the server starts listening, and `--lock-memory` also keeps it locked there so it is never paged out (see [Keeping data in RAM](https://kruskowski.github.io/muninn/operations/memory.html)). A container may lock only as much memory as the Docker daemon's default limit allows (8 MiB or 64 KiB, depending on the host), so `--lock-memory` needs a higher limit: `--ulimit memlock=-1:-1` (unlimited). Without it the server does not start and says how much it needs:

```sh
docker run -d --name muninn \
  -p 127.0.0.1:7700:7700 -v muninn-data:/data -e MUNINN_API_KEY \
  --ulimit memlock=-1:-1 \
  ghcr.io/kruskowski/muninn:1.2.0 \
  serve --data /data --addr 0.0.0.0:7700 --lock-memory
```

In Docker Compose:

```yaml
services:
  muninn:
    image: ghcr.io/kruskowski/muninn:1.2
    command: ["serve", "--data", "/data", "--addr", "0.0.0.0:7700", "--lock-memory"]
    ulimits:
      memlock: -1
```

The capability `IPC_LOCK` (`--cap-add IPC_LOCK`, `cap_add: [IPC_LOCK]`) also lifts the limit, but only for a process running as root inside the container: the image runs as the unprivileged user 65532, which does not receive added capabilities (Docker sets no ambient capabilities). So with this image, raise the limit with `--ulimit` rather than adding the capability; `--cap-add IPC_LOCK` works only together with `--user 0`, which gives up running unprivileged.

Kubernetes has no setting for the limit: containers get the container runtime's limit (for containerd, `LimitMEMLOCK=infinity` in its systemd unit raises it for every container on the node), and a capability added in `securityContext` takes effect only for containers that run as root, for the same reason as above. Locked memory counts towards the container's memory limit, so set that above the size of the data (`mapped_bytes` in `GET /v1/stats`) plus room for the server's own memory.

## Stopping and upgrading

`docker stop` sends SIGTERM: muninn stops accepting connections, lets open requests finish (up to 30 seconds), writes recent documents to their data files and closes the database. Acknowledged writes are already in the write-ahead log (on disk, with the default `--durability each`), but a clean shutdown makes the next start faster. Docker only waits 10 seconds by default before killing the server, so give it more time: `docker stop -t 60`, `stop_grace_period: 60s` in Compose, or `terminationGracePeriodSeconds: 60` in Kubernetes.

To upgrade, stop and remove the container and start the new image with the same volume.

## Using a directory of the host

A bind mount (`-v /srv/muninn:/data`) must be writable by user 65532, or run the container as the directory's owner:

```sh
docker run -d --user "$(id -u):$(id -g)" -v /srv/muninn:/data -p 127.0.0.1:7700:7700 \
  -e MUNINN_API_KEY ghcr.io/kruskowski/muninn:1.0.1
```

## Command-line tools

The image runs every `muninn` command. The direct commands need the data directory to themselves, so stop the server first:

```sh
docker stop muninn
docker run --rm -v muninn-data:/data ghcr.io/kruskowski/muninn:1.0.1 stats --data /data
docker start muninn
```

## Building the image yourself

From a checkout of the repository:

```sh
docker build -t muninn .
```

This compiles muninn inside the build. The release images are instead assembled from the release binaries (`--build-arg BINARY=prebuilt`, see the `Dockerfile`).
