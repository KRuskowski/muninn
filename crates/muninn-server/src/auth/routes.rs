//! Which role every route needs. The router registers routes only through
//! this table (`server::router` panics on a route missing here), and a
//! request whose route is not found here needs `admin` on every
//! collection, so a forgotten entry fails closed.

use super::policy::Role;

/// What a route needs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Need {
  /// Nothing: anyone may call it.
  Public,
  /// At least this role.
  Role(Role),
}

/// Which collections a route's permission is judged on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Target {
  /// The server as a whole: the role on every collection (`"*"`).
  Server,
  /// The collection in the path (`{name}`).
  Collection,
  /// Some collections, which the handler checks one by one (listings
  /// show only collections the principal may read; a backup checks each
  /// collection it writes). The role on any collection lets the request
  /// through to the handler.
  Each,
}

/// One route of the API.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Route {
  /// `GET`, `PUT`, `POST` or `DELETE`.
  pub method: &'static str,
  /// The route template, as the router knows it.
  pub path: &'static str,
  pub need: Need,
  pub target: Target,
}

const fn route(
  method: &'static str,
  path: &'static str,
  need: Need,
  target: Target,
) -> Route {
  Route {
    method,
    path,
    need,
    target,
  }
}

const READ: Need = Need::Role(Role::Read);
const WRITE: Need = Need::Role(Role::Write);
const ADMIN: Need = Need::Role(Role::Admin);
use Target::{Collection, Each, Server};

/// Every route, in the order `/metrics` lists them.
pub(crate) const ROUTES: &[Route] = &[
  route("GET", "/metrics", ADMIN, Server),
  route("GET", "/v1/health", Need::Public, Server),
  route("GET", "/v1/stats", READ, Each),
  route("POST", "/v1/backup", ADMIN, Each),
  route("GET", "/v1/collections", READ, Each),
  route("PUT", "/v1/collections/{name}", ADMIN, Collection),
  route("GET", "/v1/collections/{name}", READ, Collection),
  route("DELETE", "/v1/collections/{name}", ADMIN, Collection),
  route(
    "POST",
    "/v1/collections/{name}/documents",
    WRITE,
    Collection,
  ),
  route(
    "DELETE",
    "/v1/collections/{name}/documents",
    WRITE,
    Collection,
  ),
  route(
    "POST",
    "/v1/collections/{name}/documents:bulk",
    WRITE,
    Collection,
  ),
  route(
    "POST",
    "/v1/collections/{name}/documents:write",
    WRITE,
    Collection,
  ),
  route("GET", "/v1/collections/{name}/documents", READ, Collection),
  route(
    "POST",
    "/v1/collections/{name}/documents:scan",
    READ,
    Collection,
  ),
  route(
    "GET",
    "/v1/collections/{name}/documents/{id}",
    READ,
    Collection,
  ),
  route("POST", "/v1/collections/{name}/search", READ, Collection),
  route("POST", "/v1/collections/{name}/flush", WRITE, Collection),
  route("POST", "/v1/collections/{name}/compact", ADMIN, Collection),
  // MCP (only routed with ServerConfig::mcp): each tool checks the role
  // it needs on its collection, like the listings. GET and DELETE answer
  // 405 (no event stream, no sessions) to whoever may use the endpoint.
  route("POST", "/mcp", READ, Each),
  route("GET", "/mcp", READ, Each),
  route("DELETE", "/mcp", READ, Each),
  // Where MCP clients learn which identity provider signs tokens for
  // this server (RFC 9728): before they have a token.
  route(
    "GET",
    "/.well-known/oauth-protected-resource",
    Need::Public,
    Server,
  ),
  route(
    "GET",
    "/.well-known/oauth-protected-resource/{*path}",
    Need::Public,
    Server,
  ),
];

/// The entry for `method` (`HEAD` counts as `GET`) on route template
/// `path`.
pub(crate) fn find(method: &str, path: &str) -> Option<&'static Route> {
  let method = if method == "HEAD" { "GET" } else { method };
  ROUTES.iter().find(|r| r.method == method && r.path == path)
}

/// What a request needs: its table entry; for a request that matched no
/// route (answered 404), just some read permission; for a route missing
/// from the table, `admin` on everything.
pub(crate) fn classify(method: &str, matched: Option<&str>) -> Route {
  match matched {
    None => route("", "", READ, Each),
    Some(p) => find(method, p)
      .copied()
      .unwrap_or_else(|| route("", "", ADMIN, Server)),
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn unknown_entries_fail_closed() {
    let r = classify("POST", Some("/v1/new-admin-thing"));
    assert_eq!((r.need, r.target), (ADMIN, Server));
    let r = classify("PATCH", Some("/v1/collections/{name}"));
    assert_eq!((r.need, r.target), (ADMIN, Server));
    let r = classify("GET", None);
    assert_eq!((r.need, r.target), (READ, Each));
    assert_eq!(find("HEAD", "/v1/health").unwrap().need, Need::Public);
  }

  #[test]
  fn every_route_is_listed_once() {
    for (i, r) in ROUTES.iter().enumerate() {
      assert!(
        ROUTES[..i]
          .iter()
          .all(|o| (o.method, o.path) != (r.method, r.path)),
        "{} {} twice",
        r.method,
        r.path
      );
      assert_eq!(
        r.target == Collection,
        r.path.contains("{name}"),
        "{} {}",
        r.method,
        r.path
      );
    }
  }
}
