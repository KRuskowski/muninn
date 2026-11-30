# HTTPS and client certificates

From version 1.2 on, `muninn serve` can encrypt its traffic itself (HTTPS), so it can run on a network without a separate proxy in front of it. It can also require client certificates (mutual TLS), so that only machines holding a certificate from your own certificate authority can connect at all. Certificates are reloaded while the server runs, so short-lived certificates from ACME (Let's Encrypt and the like) or an internal CA work without restarts.

muninn uses [rustls](https://github.com/rustls/rustls) for TLS; it does not need OpenSSL. It speaks TLS 1.3 and 1.2 with rustls's default (modern) cipher suites, and HTTP/1.1.

## Turning on HTTPS

Give the server a certificate and its private key, both as PEM files:

```sh
export MUNINN_API_KEY=$(openssl rand -hex 32)
muninn serve --data ./data --addr 0.0.0.0:7700 \
  --tls-cert /etc/muninn/tls/cert.pem --tls-key /etc/muninn/tls/key.pem \
  --allowed-host search.example.com
```

The same can be set with the environment variables `MUNINN_TLS_CERT` and `MUNINN_TLS_KEY`. The server checks both files before it opens the database and refuses to start if they are unreadable, are not PEM, or the key does not belong to the certificate. At startup it logs the address and the certificate in use with its SHA-256 fingerprint:

```text
INFO listening on https://0.0.0.0:7700
INFO TLS certificate /etc/muninn/tls/cert.pem (SHA-256 3F:9A:...:C2)
```

- **The certificate file** holds the server's certificate first, followed by the intermediate certificates clients need to verify it (the "full chain" file most certificate authorities and ACME clients produce, `fullchain.pem` with certbot).
- **The key file** may hold a PKCS#8 key (`BEGIN PRIVATE KEY`), an RSA key (`BEGIN RSA PRIVATE KEY`) or an EC key (`BEGIN EC PRIVATE KEY`). It must not be encrypted with a passphrase. Make it readable only by the user the server runs as.
- **Host names still matter.** HTTPS does not change the Host check: add every name clients use (the names in the certificate) with `--allowed-host` or `MUNINN_ALLOWED_HOSTS`.
- **HTTPS does not replace the API key.** It keeps the traffic and the key secret on the way, but anyone who can reach the port can still connect. On any address other than a loopback one the server needs an API key, unless it requires client certificates (see below) or runs with `--insecure-no-auth`.
- **One port, one protocol.** With `--tls-cert` the port only speaks HTTPS. A client that sends plain HTTP to it gets `400 Bad Request` with the message `this server speaks HTTPS on this port: use an https:// address`, so a wrong URL is easy to spot.

### Trying it with a self-made certificate

For a test, or for a network where you run your own certificate authority, OpenSSL makes one in four commands. The certificate must name every host name and IP address clients use (`subjectAltName`):

```sh
# A certificate authority (keep ca.key safe; ca.pem is public).
openssl req -x509 -new -nodes -newkey ec -pkeyopt ec_paramgen_curve:P-256 \
  -keyout ca.key -out ca.pem -days 3650 -subj "/CN=example muninn CA"
# The server's key, and its certificate signed by the CA.
openssl req -new -nodes -newkey ec -pkeyopt ec_paramgen_curve:P-256 \
  -keyout key.pem -out server.csr -subj "/CN=search.example.com"
printf 'subjectAltName=DNS:search.example.com,DNS:localhost,IP:127.0.0.1\nextendedKeyUsage=serverAuth\n' > server.ext
openssl x509 -req -in server.csr -CA ca.pem -CAkey ca.key -CAcreateserial \
  -days 365 -extfile server.ext -out cert.pem
```

Clients then trust `ca.pem`:

```sh
muninn serve --data ./data --tls-cert cert.pem --tls-key key.pem &
curl --cacert ca.pem https://localhost:7700/v1/health
```

Installing `ca.pem` in the operating system's certificate store (on Debian and Ubuntu: copy it to `/usr/local/share/ca-certificates/example-muninn-ca.crt` and run `update-ca-certificates`; on Windows: import it into "Trusted Root Certification Authorities") makes every program on that machine trust the server, including the `muninn` command.

## Clients

Any HTTPS client works: `curl https://...`, Python `requests`, browsers, and so on. The `muninn backup --server` command speaks HTTPS too:

```sh
muninn backup --server https://search.example.com:7700 --to /backups/today
```

It trusts the certificate authorities of the operating system (on Linux the system's CA file, or the files named by `SSL_CERT_FILE` / `SSL_CERT_DIR` when set; on Windows the system certificate store), so a certificate from a public CA, or from a company CA installed on the machine, works without further settings. For a CA that is not installed, name its certificate with `--tls-ca ca.pem` (or `MUNINN_TLS_CA`); it is trusted in addition to the system's. A server certificate from an unknown CA is refused with a message saying so.

## Renewing certificates without a restart

The server reads the certificate and key files (and the client CA file, see below) again every 5 seconds (`--tls-reload-interval S`, at most 86400; `0` turns the checks off) and, on Linux, whenever it receives SIGHUP. When the files changed and make a working pair, new connections get the new certificate at once; connections already open keep the one they started with. The log says so, with the new fingerprint:

```text
INFO TLS certificate reloaded from /etc/muninn/tls/cert.pem (SHA-256 51:0D:...:7E); new connections use it
```

**A broken renewal does not take the server down.** If the new files cannot be used (a half-written file, a key that does not belong to the certificate, a missing file), the server logs the problem and keeps serving the previous certificate and client CA:

```text
ERROR TLS files not reloaded, the previous certificate and client CA stay in use: /etc/muninn/tls/cert.pem with key /etc/muninn/tls/key.pem: keys may not be consistent: KeyMismatch
```

The error is repeated at every check until the files work, and the server takes them as soon as they do, so a renewal tool that writes the key and the certificate one after the other works in either order. Watch for this error in your log monitoring: the old certificate eventually expires, and a client CA you meant to replace is still accepted.

Typical setups:

- **certbot, lego, acme.sh and other ACME clients:** point `--tls-cert` at the full-chain file and `--tls-key` at the key file of the live certificate (with certbot `/etc/letsencrypt/live/NAME/fullchain.pem` and `privkey.pem`). The 5-second check picks up renewals; to apply them at once, send SIGHUP from the client's deploy hook, for example `systemctl kill -s HUP muninn` or `docker kill --signal HUP muninn`. Make sure the user the server runs as can read the files (certbot makes its archive readable only by root).
- **Kubernetes with cert-manager, or any certificate in a Secret:** mount the Secret as a volume and point the server at its files (`/tls/tls.crt` and `/tls/tls.key`). Kubernetes replaces the files when the Secret changes, and the server picks them up within seconds. (Mount the whole volume, not single files with `subPath`: those are never updated.)
- **An internal CA with short-lived certificates:** replace the files, and the server uses the new certificate within seconds.

## Client certificates (mutual TLS)

With `--tls-client-ca` (or `MUNINN_TLS_CLIENT_CA`) the server requires every client to present a certificate signed by one of the CA certificates in that PEM file. Connections without one, or with one from another CA, are refused during the TLS handshake, before any request is read. This suits machine-to-machine setups where you issue a certificate to every service that may use the database.

```sh
muninn serve --data ./data --addr 0.0.0.0:7700 \
  --tls-cert cert.pem --tls-key key.pem --tls-client-ca clients-ca.pem
```

- Every certificate the CA has signed is accepted, so use a CA dedicated to the clients of this server, not one that also signs other certificates. muninn does not check certificate revocation lists: to lock out a client, use short-lived client certificates, or replace the client CA (see below).
- Client certificates authenticate every connection, so on a non-loopback address the server starts without an API key. If an API key is set too, it is still required on every request.
- Browsers send a client certificate installed in them by themselves, also when a page of another site makes them send a request. So unless every request must carry a key or token (an API key, or an access file without a `[proxy]` section, see [Users, roles and single sign-on](auth.md)), a request carrying an `Origin` header (which browsers add to cross-site requests) is only served if that origin's host is one of the allowed host names; `--allowed-host '*'` does not change that. The same holds for a signing-in proxy's users, whose session the browser also adds by itself. Programs such as curl send no `Origin` and are not affected.
- Refused handshakes are not logged by default, since anything on the network can cause them; with `--log-level debug` the log shows each one and why (for example `TLS handshake with 10.0.0.7:51234: peer sent no certificates`).
- Health checks need a certificate as well. Tools that cannot present one (a Kubernetes HTTP probe, for example) can check that the port accepts connections instead (`tcpSocket` probe).

A client certificate is made like the server certificate above, with its own CA, `extendedKeyUsage=clientAuth` instead of `serverAuth`, and no host names:

```sh
openssl req -x509 -new -nodes -newkey ec -pkeyopt ec_paramgen_curve:P-256 \
  -keyout clients-ca.key -out clients-ca.pem -days 3650 -subj "/CN=muninn clients CA"
openssl req -new -nodes -newkey ec -pkeyopt ec_paramgen_curve:P-256 \
  -keyout client.key -out client.csr -subj "/CN=backup-job"
printf 'extendedKeyUsage=clientAuth\n' > client.ext
openssl x509 -req -in client.csr -CA clients-ca.pem -CAkey clients-ca.key \
  -CAcreateserial -days 365 -extfile client.ext -out client.pem

curl --cacert ca.pem --cert client.pem --key client.key https://localhost:7700/v1/health
muninn backup --server https://localhost:7700 --tls-ca ca.pem \
  --tls-client-cert client.pem --tls-client-key client.key --to /backups/today
```

`muninn backup` also takes the client certificate from `MUNINN_TLS_CLIENT_CERT` and `MUNINN_TLS_CLIENT_KEY`. When the server refuses it, the command says why: "the server requires a client certificate" (none was sent) or "the server refused the client certificate" (not signed by the server's client CA, or expired).

### Replacing the client CA: locking clients out

The client CA file is reloaded like the certificate. Replace it with a CA that does not sign the clients you want to lock out (for example a new CA whose certificates you give only to the remaining clients), and within one check interval (or at once, with SIGHUP):

- new connections are only accepted with a certificate from the new CA, and
- connections opened under the previous client CA are closed after the request they are serving, so a client cannot keep using a connection it opened before. Its next connection is refused.

The log confirms it with the fingerprints of the CA certificates now in use:

```text
INFO TLS client CA reloaded from /etc/muninn/tls/clients-ca.pem (SHA-256 9C:41:...:0B); only client certificates it signs are accepted now, and connections opened under the previous client CA are closed after their current request
```

Compare the fingerprint with `openssl x509 -in clients-ca.pem -noout -fingerprint -sha256`: the lock-out has taken effect once this line shows the new CA. If an error line appears instead ("TLS files not reloaded, the previous certificate and client CA stay in use"), the new file could not be used and **the previous CA is still accepted**; the error repeats at every check ("TLS files still not usable, ...") until the file is fixed. A broken file never turns client certificates off: the server keeps requiring the previous CA. A new server certificate alone (a renewal) does not close any connection.

## Timeouts and limits

A client must complete the TLS handshake within `--header-timeout` (10 seconds) of connecting, or it is disconnected; then it has `--header-timeout` again to send its request headers. A connection counts against `--max-connections` from the moment it is accepted, handshake included, so clients that connect and never finish the handshake cannot hold the server's connections for long. All other [limits](server.md#limits) apply to HTTPS exactly as to HTTP.

When the server closes a connection, it ends the TLS session properly (with a `close_notify` alert) and still reads and discards what the client was sending, as over HTTP, so an early error answer (a body that is too large, say) reaches the client instead of being lost in a connection reset.

## In Docker

Mount the certificate files read-only and name them in the environment:

```sh
docker run -d --name muninn -p 7700:7700 -v muninn-data:/data \
  -v /etc/muninn/tls:/tls:ro \
  -e MUNINN_TLS_CERT=/tls/cert.pem -e MUNINN_TLS_KEY=/tls/key.pem \
  -e MUNINN_API_KEY -e MUNINN_ALLOWED_HOSTS=search.example.com \
  ghcr.io/kruskowski/muninn:1.2
```

The server runs as user 65532 in the container, so that user must be able to read the files (for example `chmod 0640` with group 65532, or `0644` for the certificate and a key readable by 65532). Renewed files are picked up within seconds; `docker kill --signal HUP muninn` applies them at once. More in [docs/DOCKER.md](https://github.com/KRuskowski/muninn/blob/main/docs/DOCKER.md#https).

## Behind a reverse proxy

Built-in HTTPS and a reverse proxy (nginx, Caddy, Traefik, HAProxy, a cloud load balancer) can be combined in three ways:

- **The proxy ends TLS** and talks plain HTTP to muninn on `127.0.0.1`. This is the simplest when the proxy runs on the same machine; muninn needs no certificate. Allow the host name the proxy sends with `--allowed-host`, or make the proxy send `Host: localhost`.
- **The proxy ends TLS and connects to muninn over HTTPS again**, when the proxy runs on another machine or the network between them is not trusted. Give muninn a certificate for the name the proxy connects to and make the proxy verify it; with nginx:

  ```nginx
  location / {
    proxy_pass https://muninn.internal:7700;
    proxy_ssl_trusted_certificate /etc/nginx/muninn-ca.pem;
    proxy_ssl_verify on;
    proxy_ssl_name muninn.internal;
    proxy_set_header Host muninn.internal;
  }
  ```

  To have muninn accept only the proxy, give the proxy a client certificate and start muninn with `--tls-client-ca` (in nginx: `proxy_ssl_certificate` and `proxy_ssl_certificate_key`).
- **The proxy passes TLS through** (TCP mode, for example HAProxy `mode tcp` or an nginx `stream` block): muninn does the TLS itself, and clients see its certificate. Client certificates then work end to end.

muninn does not read `X-Forwarded-For` or similar headers; its logs show the proxy's address as the client.
