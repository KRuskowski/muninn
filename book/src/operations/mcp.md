# AI agents (MCP)

AI agents such as Claude Code, Claude Desktop and other assistants can search and edit a muninn database themselves through the [Model Context Protocol](https://modelcontextprotocol.io) (MCP). muninn has an MCP server built in, in two forms:

- **On the agent's machine**: the agent starts `muninn mcp`, which opens a data directory directly (no server needed) or forwards to a running server. This is the simplest setup for one person.
- **In the server**: `muninn serve --mcp` adds the endpoint `/mcp`, which agents reach over HTTP(S) with an API key or by signing in with your identity provider. Everything that protects the HTTP API protects it too: HTTPS, API keys, single sign-on, roles, host name checks, request limits and the audit log. An agent can do exactly what its key or its user may do.

Agents search by meaning with text alone: in a collection with an [embedding model](../concepts/embeddings.md), `search_text` turns the query into a vector inside muninn and finds documents that mean the same thing even when they use other words, and documents the agent writes get their vectors from their text. Agents never need to produce vectors themselves; `search_vector` is there for those that have them.

## What an agent can do

The server offers tools; the agent decides when to call them.

| tool | role needed | what it does |
|---|---|---|
| `list_collections` | `read` | the collections the caller may read, with their text fields, vector dimension, embedding model (`semantic_search`), filterable fields and number of documents |
| `search_text` | `read` | search with a text query: by meaning and keywords together in a collection with an embedding model (`mode` `hybrid`, the default there; `semantic` for meaning only, `keyword` for words only), by keywords (BM25) elsewhere; with an optional filter, a choice of fields and per-field weights |
| `search_vector` | `read` | the documents nearest to a vector, with an optional filter |
| `find_similar` | `read` | the documents most similar to a stored document (by its vector) |
| `get_documents` | `read` | documents by id: text fields and payload, and the vector if asked |
| `scan_documents` | `read` | all documents, or those matching a filter, page by page |
| `upsert_documents` | `write` | adds documents, or replaces those with the same id; all of one call or none (in a collection with an embedding model, text is enough: muninn makes the vectors) |
| `delete_documents` | `write` | deletes documents by id |

Results are short JSON: search hits carry the id, the score and the payload, and every result says how long it took. When a call cannot be done (an unknown collection, a filter with a mistake, a collection the caller may not use), the agent gets the reason as the tool's result, so it can correct itself.

The tools that change data are only offered to callers who have the `write` role on some collection. Three switches offer the read tools only, whatever the role: `muninn mcp --read-only`, `muninn serve --mcp-read-only` for everyone on a server, and a server started with `--read-only`.

## Claude Code

### On your machine

Let Claude Code start muninn on a data directory:

```text
claude mcp add --transport stdio muninn -- muninn mcp --data /path/to/data
```

`muninn mcp --data` opens the database itself, so no server may have the directory open for writing at the same time (it then fails and says so; see the next section), unless it only reads (`--read-only`, below). The directory must exist: give its absolute path, since the agent may start muninn in another working directory (a path that leads nowhere is refused with the absolute path it was taken for, rather than starting an empty database). With `--read-only` it opens the database for reading only and offers only the read tools:

```text
claude mcp add --transport stdio muninn -- muninn mcp --data /path/to/data --read-only
```

A read-only `muninn mcp` does not get in the way of the program that keeps the data up to date: an indexer (or a server) can open the same directory for writing while any number of agent sessions read it, and each request an agent makes sees what was written up to then. Nothing needs to be restarted or reopened. With `--block-writers` it keeps writers out instead, for as long as it runs, and shows the database as it was when it started.

For collections with an embedding model, `muninn mcp --data` reads the model from the models directory (`--models DIR` or `MUNINN_MODELS`, default `~/.local/share/muninn/models` on Linux); fetch it once with `muninn model fetch bge-small-en-v1.5`. Without it the agent still has keyword search, and `search_text` by meaning explains what is missing.

### Through a running server

Start the server with `--mcp` (or `MUNINN_MCP=1`). Without it, `/mcp` does not exist. Before anyone else can reach the server, give it an API key or an access file (see [Running the server](server.md#requiring-an-api-key)):

```sh
{{#include ../../samples/mcp/00-serve.sh}}
```

Then connect Claude Code to its `/mcp` endpoint with a key in a header:

```text
claude mcp add --transport http muninn http://127.0.0.1:7700/mcp \
  --header "Authorization: Bearer $MUNINN_KEY"
```

Or let Claude Code start `muninn mcp --url`, which forwards to the server. It is the same, and it also works with clients that only start local programs:

```text
claude mcp add --env MUNINN_API_KEY=$MUNINN_KEY --transport stdio muninn -- \
  muninn mcp --url https://search.example.com
```

`muninn mcp --url` takes the same HTTPS options as `muninn backup`: `--tls-ca` to trust a company CA, `--tls-client-cert` and `--tls-client-key` for a server that wants client certificates. Its `--read-only` asks the server for the read tools only.

Give an agent a key with no more rights than it needs: a `read` key for searching, a `write` key limited to the collections it should change (see [Users, roles and single sign-on](auth.md)). With an access file, the audit log records every tool call: who called which tool on which collection, and the outcome, including calls that were refused (a write tool for a reader is logged with status 403, a tool that does not exist with 404).

### Signing in with your identity provider

When the access file names an identity provider (`[[oidc]]`), the server publishes where agents get their tokens, as the MCP authorization rules describe: `/.well-known/oauth-protected-resource` names the provider, and a request to `/mcp` without a token is answered with `401` and a `WWW-Authenticate` header pointing there. Claude Code then opens the provider's sign-in page in the browser, and uses the token it gets for every request; the token's groups or scopes decide the role, as for any other client.

Most providers want the agent registered as an application first. Create one (a public client with PKCE, redirect URI `http://localhost:PORT/callback`) and tell Claude Code its client id and port:

```text
claude mcp add --transport http muninn https://search.example.com/mcp \
  --client-id muninn-agents --callback-port 8765
```

The provider must issue tokens whose audience is one of the access file's `audience` values for that provider.

The token must also carry the claims your rules read, such as `groups`. Many providers put a claim into an access token only when the client asks for the matching scope; without it, sign-in succeeds and every tool call is then refused with 403. Name the scopes in the provider's section of the access file:

```toml
[[oidc]]
issuer = "https://auth.example.com/application/o/muninn/"
audience = ["muninn-agents"]
scopes = ["openid", "profile", "groups"]
```

muninn then publishes them (`scopes_supported` in `/.well-known/oauth-protected-resource`) and names them in the `401` challenge (`scope="openid profile groups"`), which is where MCP clients take the scopes to ask for. To pin the scopes on the client side instead, Claude Code takes them in the `oauth` object of the server's configuration, as one space-separated string:

```text
claude mcp add-json muninn \
  '{"type":"http","url":"https://search.example.com/mcp","oauth":{"clientId":"muninn-agents","callbackPort":8765,"scopes":"openid profile groups"}}'
```

When muninn sits behind a reverse proxy that terminates HTTPS, start it with `--mcp-public-url https://search.example.com/mcp` (or `MUNINN_MCP_PUBLIC_URL`), so the published resource matches the address agents use. If the public URL has a path prefix that the proxy strips (`https://search.example.com/db/mcp` reaching muninn as `/mcp`), the `401` points agents to `https://search.example.com/.well-known/oauth-protected-resource/db/mcp`, which lies outside the prefix: have the proxy forward that path to muninn unchanged (muninn answers it as well as `/.well-known/oauth-protected-resource/mcp` and `/.well-known/oauth-protected-resource`).

## Claude Desktop

Claude Desktop starts local programs named in its configuration file (`claude_desktop_config.json`; Settings, Developer, Edit Config). On a data directory:

```json
{
  "mcpServers": {
    "muninn": {
      "command": "muninn",
      "args": ["mcp", "--data", "/path/to/data", "--read-only"]
    }
  }
}
```

Through a server, with the key in the environment rather than on the command line:

```json
{
  "mcpServers": {
    "muninn": {
      "command": "muninn",
      "args": ["mcp", "--url", "https://search.example.com"],
      "env": {"MUNINN_API_KEY": "the key"}
    }
  }
}
```

Use the full path of `muninn` as `command` if it is not on the `PATH` Claude Desktop sees; on Windows, double the backslashes as JSON requires (`"C:\\Tools\\muninn.exe"`). Restart Claude Desktop after editing the file.

## Trying it by hand

The endpoint speaks JSON-RPC over HTTP POST, so `curl` can talk to it. A client that uses the `initialize` handshake (protocol versions 2025-11-25, 2025-06-18 and 2025-03-26):

```sh
{{#include ../../samples/mcp/01-create.sh}}
```

```sh
{{#include ../../samples/mcp/02-initialize.sh}}
```

```json
{{#include ../../samples/mcp/02-initialize.out}}
```

A request of protocol version 2026-07-28, which needs no handshake: it names its version in `_meta`, and repeats the version, the method and the tool in headers:

```sh
{{#include ../../samples/mcp/03-search.sh}}
```

```json
{{#include ../../samples/mcp/03-search.out}}
```

`muninn mcp` reads the same messages on standard input, one per line, and writes the answers to standard output:

```sh
{{#include ../../samples/mcp/04-stdio.sh}}
```

```json
{{#include ../../samples/mcp/04-stdio.out}}
```

The [HTTP API reference](../reference/http-api.md#mcp-post-mcp) describes the endpoint in detail: protocol versions, headers, errors and limits.
