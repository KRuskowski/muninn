# Users, roles and single sign-on

One API key that may do everything (`--api-key`) is enough for a server only your own program talks to. When several people or services share a server, give each of them their own credentials with only the permissions they need, and let your identity provider (Authentik, Keycloak, Entra ID and the like) decide who they are. All of that is set in an **access file**:

```sh
{{#include ../../samples/access/00-serve.sh}}
```

The server reads the file again within two seconds of a change, so adding or revoking a key needs no restart. A new version that does not load (a typo, a missing field) is logged as an error and the rules before it stay in force; check a file before you install it with `muninn auth check FILE`. `--api-key` keeps working beside the access file and may still do everything. The variable `MUNINN_AUTH_CONFIG` can name the file instead of `--auth-config`.

## Roles and collections

Every credential has one of three roles, each including the ones before it:

| role | may |
|---|---|
| `read` | search, fetch and list documents, describe collections, read statistics |
| `write` | also add, replace and delete documents, flush |
| `admin` | also create and drop collections, compact, make backups, read `/metrics` |

A role can be limited to some collections (`collections = ["notes", "images"]`; `"*"` or leaving it out means all, also collections created later). Listing collections and `GET /v1/stats` show only the collections the caller may read. Things that concern the whole server, `/metrics` and a backup of all collections, need the role on all collections; a backup of named collections needs `admin` on each of them. `GET /v1/health` is always public, for load balancers and container health checks.

A request without valid credentials is answered with `401 unauthenticated` (and a `WWW-Authenticate: Bearer` header); a request from someone who is known but lacks the permission gets `403 forbidden`, with a message that says who they are, what the request needs and what they have:

```sh
{{#include ../../samples/access/03-reader-writes.sh}}
```

```json
{{#include ../../samples/access/03-reader-writes.out}}
```

A collection outside one's collections is refused with 403 whether or not it exists, so names cannot be probed.

## API keys

The access file stores only the SHA-256 digest of each key, so the file itself gives nobody access. `muninn auth new-key` makes a random key (256 bits) and its entry:

```text
$ muninn auth new-key --name search-app --role read --collection notes >> access.toml
New API key "search-app" (shown only now; the access file keeps only its SHA-256):

  muninn_kq2Vb0yQ4t1V9...

Give it to the client ("Authorization: Bearer <key>") and add this entry to the access file:
```

The key goes to the terminal (standard error) and is not stored anywhere; the entry goes to standard output, here appended to the file:

```toml
[[key]]
name = "search-app"
role = "read"
collections = ["notes"]
sha256 = "6f1c..."
```

To move an existing key into the file, for example the one in `MUNINN_API_KEY`, hash it: `printf %s "$MUNINN_API_KEY" | muninn auth hash-key --name legacy --role admin`. To revoke a key, delete its entry. Clients send the key as `Authorization: Bearer <key>`:

```sh
{{#include ../../samples/access/02-reader-lists.sh}}
```

```json
{{#include ../../samples/access/02-reader-lists.out}}
```

The `name` appears in the audit log and the metrics; the key never does.

## Single sign-on with tokens

Services and programs that sign in with an identity provider (OpenID Connect, OAuth 2) send the provider's **access token** instead of a key: `Authorization: Bearer <token>`. muninn checks each token itself, with nothing between the client and muninn:

- **The signature**, with the provider's public keys. muninn fetches them over HTTPS through the provider's discovery document (`<issuer>/.well-known/openid-configuration`, whose `issuer` must be the configured one and whose `jwks_uri` must be an `https://` address; plain `http://` only to the same machine), trusting the machine's CA certificates and, with `ca_file`, an internal CA (`client_cert` and `client_key` give a client certificate to a provider that wants one). Each fetch waits at most 10 seconds and reads at most 1 MiB. muninn keeps the keys, fetches them again every hour, and at once (at most every 30 seconds) when a token names a key it does not know, so a key rotation at the provider needs no restart. RSA (RS256, PS256), elliptic-curve (ES256) and Ed25519 (EdDSA) signatures are accepted. Unsigned tokens and tokens signed with a shared secret (HS256 and the like) are always refused, and so are encrypted tokens.
- **The issuer**: the token's `iss` must be exactly the configured `issuer`.
- **The audience**: the token's `aud` must contain one of the configured `audience` values, so tokens the provider issued for other applications do not work here.
- **The validity**: not expired (`exp`, which every token must have), not before its `nbf`, not issued in the future, each with 60 seconds of leeway for clock differences.

Then **rules** map the token's claims to roles. A rule names a claim (`groups`, `roles`, `scope` or any other, nested ones with dots such as `realm_access.roles`) and a value; it matches when the claim equals the value or is a list containing it (`scope` and `scp` are split into words). Every matching rule adds its role on its collections. A valid token that matches no rule is known but may do nothing (403).

Map roles only from claims the provider controls, such as `groups`, `roles` or `scope`, never from claims users can change themselves: in Authentik and Keycloak users may be allowed to edit their user name (`preferred_username`), name and e-mail address, and so could rename themselves into a rule. The same goes for `claim = "username"` in proxy rules. `principal_claim` only names the caller in logs and metrics; the audit log always records the token's issuer and subject (`sub`) besides it.

```toml
[[oidc]]
issuer = "https://auth.example.com/application/o/muninn/"
audience = "muninn-client-id"
principal_claim = "preferred_username"   # the name in logs and metrics (default "sub")

[[oidc.rule]]
claim = "groups"
value = "muninn-writers"
role = "write"
collections = ["notes"]
```

A verified token is remembered for up to five minutes (never past its expiry), so a client that sends the same token many times pays for the signature check once. If the provider cannot be reached when muninn first needs its keys, tokens are refused with a message saying so; muninn asks again at most every 30 seconds and accepts tokens once the provider answers. Once muninn has keys, a failed refresh keeps them, but not for ever: keys that could not be refreshed for `max_key_age_seconds` (by default four refresh intervals, four hours) are dropped, and tokens are refused until the provider answers again, so a key the provider withdrew during an outage does not stay valid indefinitely.

### Worked example: Authentik service account

A program (here an ingestion job) gets its own identity in Authentik and talks to muninn directly with Authentik's tokens. The steps are for Authentik 2025 and later; names in the admin interface may differ slightly between versions.

1. **Provider and application.** In the admin interface, under *Applications*, create an application (slug `muninn`) with an *OAuth2/OpenID Provider*: client type *Confidential*; under *Advanced protocol settings* choose a **signing key** (for example the self-signed certificate Authentik ships with) and no encryption key. Without a signing key Authentik signs tokens with HS256 and the client secret, which muninn refuses. Keep the *profile* scope among the selected scopes (it puts the user name and groups into the token) and *Include claims in id_token* on (it does the same for the access token). Note the *Client ID*.
2. **Service account.** Under *Directory > Users*, create a service account, say `muninn-ingest`. Authentik shows its token (an app password) once; store it with the job, for example in a file `app-password.txt` only the job can read (curl reads it from there, so it does not appear in the process list). Add the account to a group, `muninn-writers`.
3. **muninn.** Add the provider to the access file. The issuer is `https://<authentik>/application/o/<slug>/` (with the trailing slash, as Authentik's discovery document at `https://<authentik>/application/o/<slug>/.well-known/openid-configuration` names it; muninn fetches the keys from there, at `.../application/o/<slug>/jwks/`); Authentik puts the client ID into the token's `aud`. If Authentik's certificate comes from an internal CA, add `ca_file = "/path/to/ca.pem"`:

   ```toml
   [[oidc]]
   issuer = "https://auth.example.com/application/o/muninn/"
   audience = "<client ID>"
   principal_claim = "preferred_username"

   [[oidc.rule]]
   claim = "groups"
   value = "muninn-writers"
   role = "write"
   collections = ["notes"]
   ```

4. **The job** asks Authentik for a token with the client credentials grant, giving the service account's name and token, and sends it to muninn:

   ```sh
   TOKEN=$(curl -sS https://auth.example.com/application/o/token/ \
     -d grant_type=client_credentials -d client_id="$CLIENT_ID" \
     -d username=muninn-ingest --data-urlencode password@app-password.txt \
     -d scope='openid profile' | jq -r .access_token)
   curl -sS https://muninn.example.com/v1/collections/notes/documents \
     -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
     -d '{"documents": [{"id": 1, "text": {"body": "hello"}}]}'
   ```

   The token is valid for an hour by default (the provider's *Access token validity*); ask for a new one before it expires. Its claims look like this (shortened): `"iss": "https://auth.example.com/application/o/muninn/"`, `"aud": "<client ID>"`, `"sub"` (a hashed user id by default), `"preferred_username": "muninn-ingest"`, `"groups": ["muninn-writers"]`, `"scope": "openid profile"`, `"exp"`, `"iat"`.

Authentik also accepts the provider's own client secret instead of a user name and token (`-d client_secret=...`); the token then belongs to a service account Authentik creates for the provider, named `ak-<provider name>-client_credentials`, which you add to groups like any other.

### Keycloak and Entra ID

The same settings work with other providers; what differs is where the claims come from:

- **Keycloak:** the issuer is `https://<keycloak>/realms/<realm>`; a confidential client with *Service accounts* enabled gets tokens with the client credentials grant (`client_id` and `client_secret`). Keycloak puts `account` into `aud` unless you add an *Audience* mapper for the muninn client; roles are in `realm_access.roles` (realm roles) or `resource_access.<client>.roles`, groups in `groups` once a *Group Membership* mapper adds them (turn *Full group path* off to get plain names). The service account's `preferred_username` is `service-account-<client>`.
- **Microsoft Entra ID:** with access tokens of version 2 (set `requestedAccessTokenVersion` to 2 in the API's app registration manifest) the issuer is `https://login.microsoftonline.com/<tenant ID>/v2.0` and `aud` is the API's application (client) ID. Applications use the client credentials grant with the scope `api://<application ID>/.default`; the app roles granted to them arrive in `roles`, delegated permissions of signed-in users in `scp`. `azp` names the calling application.

## Behind a signing-in proxy

A proxy that signs users in before it passes requests on (forward authentication) tells muninn who the user is in request headers. muninn believes those headers **only from the proxy's addresses**; from anyone else they are ignored:

```toml
[proxy]
trusted = ["10.0.0.7"]                  # the proxy's address(es), or ranges such as "10.0.0.0/24"
# user_header = "X-authentik-username"  # defaults: Authentik's proxy outpost
# groups_header = "X-authentik-groups"
# groups_separator = "|"

[[proxy.rule]]
claim = "groups"                        # or "username"
value = "muninn-writers"
role = "write"
collections = ["notes"]
```

Here the samples stand in for the proxy (the access file trusts `127.0.0.1`):

```sh
{{#include ../../samples/access/04-proxy-user.sh}}
```

```json
{{#include ../../samples/access/04-proxy-user.out}}
```

Clients must not be able to reach muninn around the proxy (listen on an internal address or firewall the port), and the proxy must set these headers itself rather than pass on what clients send. A request that carries the user or groups header more than once is refused (401): a proxy that adds its header instead of replacing the client's (Envoy's default, HAProxy `http-request add-header`, Caddy `header_up +...`) would otherwise let the client's copy count; configure such proxies to set or replace the header. An `Authorization: Bearer` header always takes precedence over proxy headers.

**Which address is the proxy's.** muninn sees the address the connection comes from, which is not always the client's. Behind Docker's userland proxy (published ports with `userland-proxy` on, the default in some setups), in rootless Docker or Podman, and behind Kubernetes Services that translate addresses (SNAT, `externalTrafficPolicy: Cluster`), every outside client arrives from the bridge gateway (such as `172.17.0.1`) or a node address, so trusting that address trusts everyone. Trust only an address that nothing but the proxy can connect from, and add a shared secret the proxy sends with every request:

```toml
[proxy]
trusted = ["172.18.0.5"]
secret_header = "X-Muninn-Proxy-Secret"
secret_sha256 = "..."     # printf %s "$SECRET" | sha256sum
```

With a secret, the identity headers count only from a trusted address **and** with the header whose SHA-256 is `secret_sha256` (compared in constant time); without it they are ignored. Make the secret long and random (`muninn auth new-key` makes one; use its key, not its entry), let only the proxy know it, and configure the proxy to set the header on every request it forwards: nginx `proxy_set_header`, Traefik `headers.customRequestHeaders`, and Authentik's outpost sends the `additionalHeaders` attribute of the user's groups, so set it on a group every muninn user belongs to: `additionalHeaders: {"X-Muninn-Proxy-Secret": "..."}`.

**Protection against other web sites.** A user's sign-in at the proxy is a browser session: the browser presents it with every request to the proxy, also when a page of another site makes it send one (cross-site request forgery). So for users signed in through the proxy, muninn refuses every change (anything but `GET` and `HEAD`) with `403 forbidden` unless the request declares `Content-Type: application/json` (or `application/x-ndjson`), which another site's page cannot send without the browser asking muninn first (and muninn never agrees); unless its `Origin` header, when present, names muninn's own host; and unless the browser's `Sec-Fetch-Site` header, when present, says `same-origin` (or `none`). This holds whatever `--allowed-host` accepts. Programs send the content type anyway, also on requests without a body such as `POST .../flush`; API keys and tokens are not affected, since browsers do not send them on their own.

### Worked example: Authentik proxy outpost

1. Create an application with a **Proxy Provider** in mode *Proxy*: *External host* `https://muninn.example.com` (what users and programs call), *Internal host* `http://10.0.0.20:7700` (where muninn listens). Assign the provider to an outpost, for example the embedded one.
2. Run muninn on the internal address, trusting the outpost's address and accepting the external host name, which the outpost passes on in the `Host` header:

   ```sh
   muninn serve --data /srv/muninn --addr 10.0.0.20:7700 \
     --allowed-host muninn.example.com --auth-config /etc/muninn/access.toml
   ```

   with `trusted = ["<the outpost's address>"]` and rules on the groups in the access file. The outpost sends `X-authentik-username` (the user name) and `X-authentik-groups` (the user's groups separated by `|`), and replaces any such headers a client sent with its own.
3. Do not list muninn's API paths under the provider's *Unauthenticated paths*: the outpost passes such requests on without signing anyone in, and without setting its identity headers, so whatever `X-authentik-*` headers the client sent itself may reach muninn unchanged and be believed. Only `^/v1/health$` is harmless there, since muninn answers it for everyone anyway (and with a `secret_header`, a request the outpost passes on without its headers lacks the secret too).

People then reach muninn through their browser session. Programs can go through the outpost too: with *Intercept header auth* on (the default), the outpost accepts an Authentik token in `Authorization: Bearer`, removes that header and passes the identity headers on; or they talk to muninn directly with tokens, as above.

For other forward-authentication setups (Traefik's ForwardAuth, nginx `auth_request`, oauth2-proxy), set `user_header`, `groups_header` and `groups_separator` to what the proxy sends, for example `X-Forwarded-User` and `X-Forwarded-Groups` with `,`.

## Audit log

With an access file, the server writes one line per request to standard error, at every `--log-level`:

```text
2026-11-29T20:15:02.114Z  INFO audit kind="key" principal="search-app" subject="-" issuer="-" method=POST route="/v1/collections/{name}/search" collection="notes" status=200 duration_us=412 peer=10.0.0.31
2026-11-29T20:15:02.957Z  INFO audit kind="token" principal="muninn-ingest" subject="1c0d9a4e..." issuer="https://auth.example.com/application/o/muninn/" method=DELETE route="/v1/collections/{name}" collection="notes" status=403 duration_us=35 peer=10.0.0.44
```

- `kind`: `key` (an API key; `--api-key` is named `api-key`), `token` (an identity-provider token), `proxy` (proxy headers) or `anonymous` (no or invalid credentials).
- `principal`: the key's name, the token's `principal_claim` (falling back to `sub`, then the client id), or the proxy's user.
- `subject`, `issuer`: for tokens, their `sub` and `iss`, which identify the account even where its name can be changed; `-` otherwise.
- `route`: the route template, so lines group by endpoint; `collection`: the collection in the path, or `-`.
- `status`, `duration_us`, and `peer`, the address the request came from (the proxy's, behind one).

Keys and tokens are never logged. Health checks are left out unless `health = true` in `[audit]`; `enabled = false` turns the log off. When muninn is used as a library, the lines go to the `tracing` target `muninn::audit`.

## When the access file breaks

A new version of the access file that does not load (a typo, a pasted invisible character, a file that is gone) leaves the rules loaded before in force, which also means that a key you just removed still works. muninn logs the error as soon as it notices and again every minute until the file loads, and `/metrics` shows `muninn_access_reload_failed 1` (and `muninn_access_last_load_timestamp_seconds`, when rules were last loaded); alert on it. In Docker, mount the access file's directory rather than the file itself: editors and configuration tools replace the file, and a container that mounted the file alone keeps seeing the old one.

## Per-principal metrics

With `per_principal = true` in `[metrics]`, `/metrics` also counts requests by principal: `muninn_principal_requests_total{kind, principal, class}` (`class` is the status class, `2xx`, `4xx` and so on) and the summary `muninn_principal_request_duration_seconds`. It is off by default because every principal adds series; beyond 1000 principals the rest are counted as `principal="other"`.

## Encryption

Keys and tokens are credentials: anyone who can read the traffic can use them. Serve HTTPS (`--tls-cert`, `--tls-key`, see [HTTPS and client certificates](tls.md)), or put a TLS proxy in front of muninn, or at least keep the connection on a private network. On a non-loopback address without `--tls-cert`, `muninn serve` warns at startup when credentials are configured. Client certificates (`--tls-client-ca`) work together with an access file: the certificate admits the machine, and the key, token or proxy sign-in decides what the request may do.

## The access file, annotated

```toml
{{#include ../../../docs/access.example.toml}}
```
