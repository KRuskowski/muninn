# Operations

This part is for running muninn in production: as a server, or embedded in a service that must not lose data.

- [Running the server](server.md): access, security, limits, shutdown and logs.
- [HTTPS and client certificates](tls.md): serving HTTPS, renewing certificates without a restart, mutual TLS, Docker and reverse proxies.
- [Users, roles and single sign-on](auth.md): API keys with roles and collections, identity-provider tokens (Authentik, Keycloak, Entra ID), signing-in proxies, the audit log.
- [AI agents (MCP)](mcp.md): letting Claude Code, Claude Desktop and other assistants search and edit a database, on their own machine or through the server.
- [The data directory](data-directory.md): what is on disk, and what not to do with it.
- [Backups and restore](backups.md).
- [Monitoring](monitoring.md).
- [Sizing memory and disk](sizing.md).
- [Upgrading](upgrading.md).
