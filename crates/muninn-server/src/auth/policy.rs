//! The access file (`muninn serve --auth-config FILE`, TOML) and what it
//! grants: roles, collection lists, API keys, identity-provider rules and
//! trusted proxies. `docs/access.example.toml` is the annotated example.

use std::net::IpAddr;
use std::sync::Arc;
use std::time::Duration;

use axum::http::HeaderName;
use serde::Deserialize;
use serde_json::{Map, Value};

use super::jwt::{self, Jwk};
use crate::client::TlsClientConfig;

/// What a principal may do. Each role includes the ones below it.
#[derive(
  Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Deserialize,
)]
#[serde(rename_all = "lowercase")]
pub(crate) enum Role {
  /// Search, fetch and list documents; describe collections; statistics.
  Read,
  /// Also write and delete documents, flush.
  Write,
  /// Also create and drop collections, compact, backups, `/metrics`.
  Admin,
}

impl Role {
  /// The name used in the access file.
  pub(crate) fn name(self) -> &'static str {
    match self {
      Role::Read => "read",
      Role::Write => "write",
      Role::Admin => "admin",
    }
  }
}

/// Which collections a grant covers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Collections {
  /// Every collection, also ones created later (`"*"`).
  All,
  /// Only these.
  Only(Vec<String>),
}

impl Collections {
  /// Whether `name` is covered.
  pub(crate) fn contains(&self, name: &str) -> bool {
    match self {
      Collections::All => true,
      Collections::Only(v) => v.iter().any(|c| c == name),
    }
  }
}

/// A role on some collections.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Grant {
  pub role: Role,
  pub collections: Collections,
}

impl Grant {
  /// `admin` on every collection.
  pub(crate) fn admin() -> Grant {
    Grant {
      role: Role::Admin,
      collections: Collections::All,
    }
  }
}

/// How a principal proved who it is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Kind {
  /// Nobody: the server runs without authentication, or the route is
  /// public, or the request was refused before anyone was identified.
  Anonymous,
  /// An API key (`--api-key` or a `[[key]]` of the access file).
  Key,
  /// A token of an identity provider (`[[oidc]]`).
  Token,
  /// Headers of a trusted proxy (`[proxy]`).
  Proxy,
}

impl Kind {
  /// The name in logs and metrics.
  pub(crate) fn name(self) -> &'static str {
    match self {
      Kind::Anonymous => "anonymous",
      Kind::Key => "key",
      Kind::Token => "token",
      Kind::Proxy => "proxy",
    }
  }
}

/// Who sent a request, and what they may do.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Principal {
  pub kind: Kind,
  /// The key's name, the token's principal claim or the proxy's user.
  pub name: String,
  pub grants: Vec<Grant>,
  /// For tokens: the issuer and subject (`iss`, `sub`), which identify
  /// the account even where the name claim can be changed by its user.
  pub token: Option<(String, String)>,
}

impl Principal {
  /// Whoever may do everything (a server without authentication).
  pub(crate) fn open() -> Principal {
    Principal {
      kind: Kind::Anonymous,
      name: "-".into(),
      grants: vec![Grant::admin()],
      token: None,
    }
  }

  /// Nobody, with no rights (public routes, refused requests).
  pub(crate) fn nobody() -> Principal {
    Principal {
      kind: Kind::Anonymous,
      name: "-".into(),
      grants: Vec::new(),
      token: None,
    }
  }

  /// Whether some grant gives at least `role` on `collection`, or with
  /// `None`, on every collection.
  pub(crate) fn allows(&self, role: Role, collection: Option<&str>) -> bool {
    self.grants.iter().any(|g| {
      g.role >= role
        && match collection {
          Some(c) => g.collections.contains(c),
          None => g.collections == Collections::All,
        }
    })
  }

  /// Whether some grant gives at least `role` on any collection.
  pub(crate) fn allows_some(&self, role: Role) -> bool {
    self.grants.iter().any(|g| g.role >= role)
  }

  /// Whether `collection` may be read (and so listed).
  pub(crate) fn can_read(&self, collection: &str) -> bool {
    self.allows(Role::Read, Some(collection))
  }

  /// `key "ingest"`, for messages.
  pub(crate) fn describe(&self) -> String {
    match self.kind {
      Kind::Anonymous => "anonymous requests".into(),
      Kind::Key => format!("API key {:?}", self.name),
      Kind::Token => format!("token of {:?}", self.name),
      Kind::Proxy => format!("proxy user {:?}", self.name),
    }
  }
}

// ---------------------------------------------------------------------
// Address ranges
// ---------------------------------------------------------------------

/// An IP address range (`10.0.0.0/8`, `fd00::/64`, or one address).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Cidr {
  addr: IpAddr,
  prefix: u8,
}

impl Cidr {
  /// Parses `addr[/prefix]`. Host bits must be zero.
  pub(crate) fn parse(s: &str) -> Result<Cidr, String> {
    let s = s.trim();
    let (a, p) = match s.split_once('/') {
      Some((a, p)) => (a, Some(p)),
      None => (s, None),
    };
    let addr: IpAddr = a
      .trim_matches(|c| c == '[' || c == ']')
      .parse()
      .map_err(|_| format!("{s:?} is not an IP address or range"))?;
    let max = if addr.is_ipv4() { 32 } else { 128 };
    let prefix = match p {
      None => max,
      Some(p) => {
        p.parse::<u8>().ok().filter(|&p| p <= max).ok_or_else(|| {
          format!("{s:?}: the prefix length must be 0 to {max}")
        })?
      }
    };
    let c = Cidr { addr, prefix };
    if c.network() != addr {
      return Err(format!(
        "{s:?} has bits set after the prefix; did you mean {}/{prefix}?",
        c.network()
      ));
    }
    Ok(c)
  }

  fn mask(bits: u32, prefix: u8) -> u128 {
    if prefix == 0 {
      0
    } else {
      (!0u128 << (bits - u32::from(prefix))) & (!0u128 >> (128 - bits))
    }
  }

  fn network(&self) -> IpAddr {
    match self.addr {
      IpAddr::V4(a) => {
        let m = Self::mask(32, self.prefix) as u32;
        IpAddr::V4((u32::from(a) & m).into())
      }
      IpAddr::V6(a) => {
        let m = Self::mask(128, self.prefix);
        IpAddr::V6((u128::from(a) & m).into())
      }
    }
  }

  /// Whether `ip` is in the range. IPv4 addresses mapped into IPv6
  /// (`::ffff:10.0.0.1`, as a dual-stack listener reports them) count as
  /// IPv4.
  pub(crate) fn contains(&self, ip: IpAddr) -> bool {
    match (self.addr, ip.to_canonical()) {
      (IpAddr::V4(n), IpAddr::V4(a)) => {
        let m = Self::mask(32, self.prefix) as u32;
        u32::from(a) & m == u32::from(n)
      }
      (IpAddr::V6(n), IpAddr::V6(a)) => {
        let m = Self::mask(128, self.prefix);
        u128::from(a) & m == u128::from(n)
      }
      _ => false,
    }
  }

  /// Whether the range is everything (`0.0.0.0/0`, `::/0`).
  pub(crate) fn is_everything(&self) -> bool {
    self.prefix == 0
  }
}

impl std::fmt::Display for Cidr {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    write!(f, "{}/{}", self.addr, self.prefix)
  }
}

// ---------------------------------------------------------------------
// The validated policy
// ---------------------------------------------------------------------

/// A `[[key]]`.
#[derive(Debug)]
pub(crate) struct KeyEntry {
  pub hash: [u8; 32],
  pub principal: Arc<Principal>,
}

/// A mapping rule: a claim (or proxy attribute) value gives a grant.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Rule {
  pub claim: String,
  pub value: String,
  pub grant: Grant,
}

/// Where an issuer's keys come from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum KeySource {
  /// The discovery document at this URL names the key set.
  Discovery(String),
  /// The key set at this URL.
  JwksUri(String),
  /// Keys given in the access file.
  Static(Arc<Vec<Jwk>>),
}

/// An `[[oidc]]` identity provider.
#[derive(Clone, Debug)]
pub(crate) struct Issuer {
  pub issuer: String,
  pub audiences: Vec<String>,
  pub principal_claim: String,
  pub leeway: Duration,
  pub source: KeySource,
  /// How often keys are fetched again.
  pub refresh: Duration,
  /// Least time between two fetches (unknown key ids, failures).
  pub min_refetch: Duration,
  /// Keys not fetched successfully for this long are not used any more:
  /// tokens are refused until the provider answers again.
  pub max_key_age: Duration,
  /// Extra CA and client certificate for fetching the keys.
  pub tls: TlsClientConfig,
  pub rules: Vec<Rule>,
  /// The scopes MCP clients should ask this provider for, so that their
  /// tokens carry the claims the rules need (published in the OAuth
  /// metadata of `/mcp`).
  pub scopes: Vec<String>,
}

impl Issuer {
  /// Identifies the key cache this issuer uses: the same issuer and key
  /// location in a reloaded file keeps its cached keys.
  pub(crate) fn cache_key(&self) -> String {
    match &self.source {
      KeySource::Discovery(u) => {
        format!("{}\n{u}\n{:?}", self.issuer, self.tls)
      }
      KeySource::JwksUri(u) => {
        format!("{}\njwks {u}\n{:?}", self.issuer, self.tls)
      }
      KeySource::Static(_) => String::new(),
    }
  }
}

/// The `[proxy]` section.
#[derive(Clone, Debug)]
pub(crate) struct Proxy {
  pub trusted: Vec<Cidr>,
  pub user_header: HeaderName,
  pub groups_header: HeaderName,
  pub separator: String,
  /// A header the proxy must send with this SHA-256, besides coming from
  /// a trusted address.
  pub secret: Option<(HeaderName, [u8; 32])>,
  pub rules: Vec<Rule>,
}

/// A validated access file.
#[derive(Debug)]
pub(crate) struct Policy {
  pub keys: Vec<KeyEntry>,
  pub issuers: Vec<Arc<Issuer>>,
  pub proxy: Option<Proxy>,
  /// One audit line per request.
  pub audit: bool,
  /// ... also for `GET /v1/health`.
  pub audit_health: bool,
  /// `/metrics` counts requests per principal.
  pub per_principal_metrics: bool,
  /// Warnings for the log (risky but valid settings).
  pub warnings: Vec<String>,
}

impl Policy {
  /// A summary for the log.
  pub(crate) fn summary(&self) -> String {
    let mut parts = vec![format!("{} API key(s)", self.keys.len())];
    parts.push(format!("{} identity provider(s)", self.issuers.len()));
    match &self.proxy {
      Some(p) => parts.push(format!(
        "proxy headers trusted from {}",
        p.trusted
          .iter()
          .map(ToString::to_string)
          .collect::<Vec<_>>()
          .join(", ")
      )),
      None => parts.push("no trusted proxy".into()),
    }
    if !self.audit {
      parts.push("audit log off".into());
    }
    parts.join(", ")
  }
}

// ---------------------------------------------------------------------
// Claims and rules
// ---------------------------------------------------------------------

/// The claim `name`: a top-level claim of that name, or else a path of
/// nested objects (`realm_access.roles`).
pub(crate) fn claim<'a>(
  claims: &'a Map<String, Value>,
  name: &str,
) -> Option<&'a Value> {
  if let Some(v) = claims.get(name) {
    return Some(v);
  }
  let mut parts = name.split('.');
  let mut v = claims.get(parts.next()?)?;
  for p in parts {
    v = v.as_object()?.get(p)?;
  }
  Some(v)
}

/// Whether claim `name` holds `value`: equals it (strings, numbers and
/// booleans by their text), contains it (arrays), or, for the OAuth scope
/// claims `scope` and `scp`, names it among its space-separated words.
pub(crate) fn claim_has(
  claims: &Map<String, Value>,
  name: &str,
  value: &str,
) -> bool {
  let scalar = |v: &Value| match v {
    Value::String(s) => s == value,
    Value::Number(n) => n.to_string() == value,
    Value::Bool(b) => (if *b { "true" } else { "false" }) == value,
    _ => false,
  };
  match claim(claims, name) {
    Some(Value::String(s)) if matches!(name, "scope" | "scp") => {
      s.split_ascii_whitespace().any(|w| w == value)
    }
    Some(Value::Array(a)) => a.iter().any(scalar),
    Some(v) => scalar(v),
    None => false,
  }
}

/// The grants of every rule whose claim holds its value.
pub(crate) fn grants(
  rules: &[Rule],
  claims: &Map<String, Value>,
) -> Vec<Grant> {
  rules
    .iter()
    .filter(|r| claim_has(claims, &r.claim, &r.value))
    .map(|r| r.grant.clone())
    .collect()
}

// ---------------------------------------------------------------------
// The file format
// ---------------------------------------------------------------------

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FileToml {
  #[serde(default)]
  key: Vec<KeyToml>,
  #[serde(default)]
  oidc: Vec<OidcToml>,
  proxy: Option<ProxyToml>,
  audit: Option<AuditToml>,
  metrics: Option<MetricsToml>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct KeyToml {
  name: String,
  sha256: String,
  role: Role,
  collections: Option<Vec<String>>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum OneOrMany {
  One(String),
  Many(Vec<String>),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct OidcToml {
  issuer: String,
  audience: OneOrMany,
  principal_claim: Option<String>,
  leeway_seconds: Option<u64>,
  discovery_url: Option<String>,
  jwks_uri: Option<String>,
  jwks: Option<String>,
  refresh_seconds: Option<u64>,
  max_key_age_seconds: Option<u64>,
  ca_file: Option<std::path::PathBuf>,
  client_cert: Option<std::path::PathBuf>,
  client_key: Option<std::path::PathBuf>,
  scopes: Option<Vec<String>>,
  #[serde(default)]
  rule: Vec<RuleToml>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RuleToml {
  claim: String,
  value: String,
  role: Role,
  collections: Option<Vec<String>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ProxyToml {
  trusted: Vec<String>,
  user_header: Option<String>,
  groups_header: Option<String>,
  groups_separator: Option<String>,
  secret_header: Option<String>,
  secret_sha256: Option<String>,
  #[serde(default)]
  rule: Vec<RuleToml>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct AuditToml {
  enabled: Option<bool>,
  health: Option<bool>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct MetricsToml {
  per_principal: Option<bool>,
}

/// The header with the user name that Authentik's proxy outpost sets.
pub(crate) const DEFAULT_USER_HEADER: &str = "X-authentik-username";
/// The header with the user's groups that Authentik's proxy outpost sets.
pub(crate) const DEFAULT_GROUPS_HEADER: &str = "X-authentik-groups";
/// How that header separates groups.
pub(crate) const DEFAULT_GROUPS_SEPARATOR: &str = "|";
/// Default clock leeway for token times.
pub(crate) const DEFAULT_LEEWAY: Duration = Duration::from_secs(60);
/// Default interval of key refreshes.
pub(crate) const DEFAULT_REFRESH: Duration = Duration::from_secs(3600);
/// Default age after which keys that could not be refreshed are dropped,
/// in refresh intervals.
pub(crate) const DEFAULT_MAX_KEY_AGE_REFRESHES: u32 = 4;
/// Least time between two key fetches of one provider.
pub(crate) const MIN_REFETCH: Duration = Duration::from_secs(30);

/// Whether `name` is a valid collection name (see the engine's rules:
/// 1 to 64 ASCII letters, digits, `_` or `-`).
fn collection_name_ok(name: &str) -> bool {
  (1..=64).contains(&name.len())
    && name
      .bytes()
      .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

fn collections(
  v: Option<Vec<String>>,
  at: &str,
) -> Result<Collections, String> {
  let Some(v) = v else {
    return Ok(Collections::All);
  };
  if v.is_empty() {
    return Err(format!(
      "{at}: collections is empty; list collection names, or [\"*\"] for \
       all"
    ));
  }
  if v.iter().any(|c| c == "*") {
    if v.len() > 1 {
      return Err(format!(
        "{at}: collections: \"*\" already means all collections; list it \
         alone"
      ));
    }
    return Ok(Collections::All);
  }
  for c in &v {
    if !collection_name_ok(c) {
      return Err(format!(
        "{at}: {c:?} is not a collection name (1 to 64 letters, digits, _ \
         or -)"
      ));
    }
  }
  Ok(Collections::Only(v))
}

fn parse_hash(s: &str, at: &str) -> Result<[u8; 32], String> {
  let s = s.trim();
  let s = s.strip_prefix("sha256:").unwrap_or(s);
  // Checked byte by byte before slicing: a pasted invisible character
  // (a zero-width space) must be an error, not a split inside it.
  if s.len() != 64 || !s.bytes().all(|b| b.is_ascii_hexdigit()) {
    return Err(format!(
      "{at}: sha256 must be 64 hexadecimal digits, without other \
       characters (make one with `muninn auth new-key` or `muninn auth \
       hash-key`)"
    ));
  }
  let mut out = [0u8; 32];
  for (i, b) in out.iter_mut().enumerate() {
    *b = u8::from_str_radix(&s[2 * i..2 * i + 2], 16)
      .map_err(|_| format!("{at}: sha256 must be 64 hexadecimal digits"))?;
  }
  Ok(out)
}

/// Whether `s` is an OAuth scope token (RFC 6749 section 3.3): one or
/// more of `%x21 / %x23-5B / %x5D-7E`.
fn scope_ok(s: &str) -> bool {
  !s.is_empty()
    && s.bytes().all(|b| {
      b == 0x21 || (0x23..=0x5b).contains(&b) || (0x5d..=0x7e).contains(&b)
    })
}

/// Whether `url` may be fetched: `https://`, or `http://` to this machine
/// (tests and a provider on the same host). URLs with a user part
/// (`https://user@host/`), spaces, control characters or backslashes are
/// refused: parsers disagree about them, which can make
/// `http://[::1]@evil.example/` look local.
pub(crate) fn fetchable_url(url: &str) -> bool {
  if url.bytes().any(|b| b <= b' ' || b == 0x7f || b == b'\\') {
    return false;
  }
  // The HTTP client's own reading of the URL, so that what is checked
  // here is what is fetched.
  let Ok((https, host)) = crate::client::url_host(url) else {
    return false;
  };
  let authority = url.split_once("://").map_or("", |(_, r)| r);
  let authority = authority.split(['/', '?', '#']).next().unwrap_or("");
  if authority.contains('@') {
    return false;
  }
  if https {
    return true;
  }
  host.eq_ignore_ascii_case("localhost")
    || host
      .parse::<IpAddr>()
      .is_ok_and(|ip| ip.to_canonical().is_loopback())
}

fn url_field(url: &str, what: &str, at: &str) -> Result<String, String> {
  if !fetchable_url(url) {
    return Err(format!(
      "{at}: {what} {url:?} must be an https:// URL (http:// only for \
       localhost)"
    ));
  }
  Ok(url.to_string())
}

fn rule(r: RuleToml, at: &str) -> Result<Rule, String> {
  if r.claim.trim().is_empty() {
    return Err(format!("{at}: claim is empty"));
  }
  Ok(Rule {
    claim: r.claim,
    value: r.value,
    grant: Grant {
      role: r.role,
      collections: collections(r.collections, at)?,
    },
  })
}

fn header_name(
  v: Option<String>,
  default: &str,
  at: &str,
) -> Result<HeaderName, String> {
  let s = v.unwrap_or_else(|| default.to_string());
  HeaderName::try_from(s.as_str())
    .map_err(|_| format!("{at}: {s:?} is not a valid header name"))
}

/// The discovery document of `issuer`
/// (`<issuer>/.well-known/openid-configuration`).
pub(crate) fn discovery_url(issuer: &str) -> String {
  format!(
    "{}/.well-known/openid-configuration",
    issuer.trim_end_matches('/')
  )
}

/// Parses and validates an access file.
pub(crate) fn parse(text: &str) -> Result<Policy, String> {
  let f: FileToml = toml::from_str(text).map_err(|e| e.to_string())?;
  let mut warnings = Vec::new();
  let mut keys = Vec::new();
  for (i, k) in f.key.into_iter().enumerate() {
    let at = format!("key {} ({:?})", i + 1, k.name);
    if k.name.trim().is_empty() {
      return Err(format!("key {}: name is empty", i + 1));
    }
    let hash = parse_hash(&k.sha256, &at)?;
    let principal = Principal {
      kind: Kind::Key,
      name: k.name,
      grants: vec![Grant {
        role: k.role,
        collections: collections(k.collections, &at)?,
      }],
      token: None,
    };
    let dup = |e: &KeyEntry| e.principal.name == principal.name;
    if keys.iter().any(dup) {
      return Err(format!("{at}: another key has the same name"));
    }
    if keys.iter().any(|e: &KeyEntry| e.hash == hash) {
      return Err(format!("{at}: another key has the same sha256"));
    }
    keys.push(KeyEntry {
      hash,
      principal: Arc::new(principal),
    });
  }
  let mut issuers: Vec<Arc<Issuer>> = Vec::new();
  for (i, o) in f.oidc.into_iter().enumerate() {
    let at = format!("oidc {} ({:?})", i + 1, o.issuer);
    let issuer = url_field(&o.issuer, "issuer", &at)?;
    if issuers.iter().any(|x| x.issuer == issuer) {
      return Err(format!("{at}: the issuer is listed twice"));
    }
    let audiences = match o.audience {
      OneOrMany::One(a) => vec![a],
      OneOrMany::Many(v) => v,
    };
    if audiences.is_empty() || audiences.iter().any(|a| a.is_empty()) {
      return Err(format!(
        "{at}: audience must name this server's client id or audience \
         (tokens meant for other applications are refused)"
      ));
    }
    let leeway = o.leeway_seconds.map_or(DEFAULT_LEEWAY, Duration::from_secs);
    if leeway > Duration::from_secs(600) {
      return Err(format!("{at}: leeway_seconds is at most 600"));
    }
    let refresh = o
      .refresh_seconds
      .map_or(DEFAULT_REFRESH, Duration::from_secs);
    if refresh < MIN_REFETCH {
      return Err(format!(
        "{at}: refresh_seconds is at least {}",
        MIN_REFETCH.as_secs()
      ));
    }
    let max_key_age = o
      .max_key_age_seconds
      .map_or(refresh * DEFAULT_MAX_KEY_AGE_REFRESHES, Duration::from_secs);
    if max_key_age < refresh {
      return Err(format!(
        "{at}: max_key_age_seconds is at least refresh_seconds ({})",
        refresh.as_secs()
      ));
    }
    let tls = TlsClientConfig {
      ca: o.ca_file,
      client_cert: o.client_cert,
      client_key: o.client_key,
    };
    if tls != TlsClientConfig::default() {
      crate::client::check_tls(&tls).map_err(|e| format!("{at}: {e}"))?;
    }
    let source = match (o.discovery_url, o.jwks_uri, o.jwks) {
      (None, None, None) => KeySource::Discovery(discovery_url(&issuer)),
      (Some(u), None, None) => {
        KeySource::Discovery(url_field(&u, "discovery_url", &at)?)
      }
      (None, Some(u), None) => {
        KeySource::JwksUri(url_field(&u, "jwks_uri", &at)?)
      }
      (None, None, Some(text)) => {
        let (k, notes) = jwt::parse_jwks(text.as_bytes())
          .map_err(|e| format!("{at}: jwks: {e}"))?;
        for n in notes {
          warnings.push(format!("{at}: jwks: {n} (left out)"));
        }
        KeySource::Static(Arc::new(k))
      }
      _ => {
        return Err(format!(
          "{at}: give at most one of discovery_url, jwks_uri and jwks"
        ));
      }
    };
    let rules = o
      .rule
      .into_iter()
      .enumerate()
      .map(|(j, r)| rule(r, &format!("{at}, rule {}", j + 1)))
      .collect::<Result<Vec<_>, _>>()?;
    if rules.is_empty() {
      warnings.push(format!(
        "{at}: no [[oidc.rule]]: its tokens are recognised but may do \
         nothing (403)"
      ));
    }
    let scopes = o.scopes.unwrap_or_default();
    if let Some(bad) = scopes.iter().find(|s| !scope_ok(s)) {
      return Err(format!(
        "{at}: scope {bad:?} is not a valid OAuth scope (visible ASCII, no \
         spaces, quotes or backslashes)"
      ));
    }
    let principal_claim = o.principal_claim.unwrap_or_else(|| "sub".into());
    issuers.push(Arc::new(Issuer {
      issuer,
      audiences,
      principal_claim,
      leeway,
      source,
      refresh,
      min_refetch: MIN_REFETCH,
      max_key_age,
      tls,
      rules,
      scopes,
    }));
  }
  let proxy = match f.proxy {
    None => None,
    Some(p) => {
      let at = "proxy";
      if p.trusted.is_empty() {
        return Err(
          "proxy: trusted must list the proxy's addresses (identity \
           headers from anyone else are ignored)"
            .into(),
        );
      }
      let trusted = p
        .trusted
        .iter()
        .map(|c| Cidr::parse(c).map_err(|e| format!("proxy: trusted: {e}")))
        .collect::<Result<Vec<_>, _>>()?;
      if trusted.iter().any(Cidr::is_everything) {
        warnings.push(
          "proxy: trusted contains 0.0.0.0/0 or ::/0: anyone who can reach \
           the server can claim to be any user"
            .into(),
        );
      }
      let user_header = header_name(p.user_header, DEFAULT_USER_HEADER, at)?;
      let groups_header =
        header_name(p.groups_header, DEFAULT_GROUPS_HEADER, at)?;
      let separator = p
        .groups_separator
        .unwrap_or_else(|| DEFAULT_GROUPS_SEPARATOR.into());
      if separator.is_empty() {
        return Err("proxy: groups_separator is empty".into());
      }
      let secret = match (p.secret_header, p.secret_sha256) {
        (None, None) => None,
        (Some(h), Some(d)) => Some((
          header_name(Some(h), "", at)?,
          parse_hash(&d, "proxy: secret_sha256")?,
        )),
        _ => {
          return Err(
            "proxy: give secret_header and secret_sha256 together".into(),
          );
        }
      };
      let rules = p
        .rule
        .into_iter()
        .enumerate()
        .map(|(j, r)| {
          let at = format!("proxy, rule {}", j + 1);
          if !matches!(r.claim.as_str(), "groups" | "username") {
            return Err(format!(
              "{at}: claim must be \"groups\" or \"username\" (the proxy's \
               headers), not {:?}",
              r.claim
            ));
          }
          rule(r, &at)
        })
        .collect::<Result<Vec<_>, _>>()?;
      if rules.is_empty() {
        warnings.push(
          "proxy: no [[proxy.rule]]: proxy users are recognised but may do \
           nothing (403)"
            .into(),
        );
      }
      Some(Proxy {
        trusted,
        user_header,
        groups_header,
        separator,
        secret,
        rules,
      })
    }
  };
  if keys.is_empty() && issuers.is_empty() && proxy.is_none() {
    warnings.push(
      "the access file has no keys, identity providers or proxy: every \
       request except GET /v1/health is refused"
        .into(),
    );
  }
  let audit = f.audit.unwrap_or(AuditToml {
    enabled: None,
    health: None,
  });
  let per_principal_metrics =
    f.metrics.and_then(|m| m.per_principal).unwrap_or(false);
  Ok(Policy {
    keys,
    issuers,
    proxy,
    audit: audit.enabled.unwrap_or(true),
    audit_health: audit.health.unwrap_or(false),
    per_principal_metrics,
    warnings,
  })
}

#[cfg(test)]
mod tests {
  use super::*;
  use serde_json::json;

  const HASH: &str =
    "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08";
  /// Upper case, as some tools print digests.
  const OTHER: &str =
    "60303AE22B998861BCE3B28F33EEC1BE758A213C86C93C076DBE9F558C11C752";

  fn claims(v: Value) -> Map<String, Value> {
    v.as_object().unwrap().clone()
  }

  #[test]
  fn roles_are_ordered_and_grants_scope_collections() {
    assert!(Role::Read < Role::Write && Role::Write < Role::Admin);
    let p = Principal {
      kind: Kind::Key,
      name: "k".into(),
      grants: vec![
        Grant {
          role: Role::Read,
          collections: Collections::All,
        },
        Grant {
          role: Role::Write,
          collections: Collections::Only(vec!["docs".into()]),
        },
      ],
      token: None,
    };
    assert!(p.allows(Role::Read, Some("any")));
    assert!(p.allows(Role::Read, None));
    assert!(p.allows(Role::Write, Some("docs")));
    assert!(!p.allows(Role::Write, Some("other")));
    assert!(!p.allows(Role::Write, None));
    assert!(!p.allows(Role::Admin, Some("docs")));
    assert!(p.allows_some(Role::Write) && !p.allows_some(Role::Admin));
    assert!(!Principal::nobody().allows_some(Role::Read));
    assert!(Principal::open().allows(Role::Admin, None));
  }

  #[test]
  fn address_ranges() {
    let c = Cidr::parse("10.1.0.0/16").unwrap();
    assert!(c.contains("10.1.200.3".parse().unwrap()));
    assert!(!c.contains("10.2.0.1".parse().unwrap()));
    assert!(c.contains("::ffff:10.1.0.9".parse().unwrap()));
    assert!(!c.contains("fd00::1".parse().unwrap()));
    let one = Cidr::parse("192.168.1.7").unwrap();
    assert!(one.contains("192.168.1.7".parse().unwrap()));
    assert!(!one.contains("192.168.1.8".parse().unwrap()));
    let v6 = Cidr::parse("fd00:1::/32").unwrap();
    assert!(v6.contains("fd00:1:ffff::1".parse().unwrap()));
    assert!(!v6.contains("fd00:2::1".parse().unwrap()));
    assert!(
      Cidr::parse("[::1]")
        .unwrap()
        .contains("::1".parse().unwrap())
    );
    let all = Cidr::parse("0.0.0.0/0").unwrap();
    assert!(all.is_everything() && all.contains("8.8.8.8".parse().unwrap()));
    for bad in ["10.1.0.1/16", "10.0.0.0/33", "x", "10.0.0.0/", "::/129"] {
      assert!(Cidr::parse(bad).is_err(), "{bad}");
    }
    assert_eq!(Cidr::parse("fd00::/8").unwrap().to_string(), "fd00::/8");
  }

  #[test]
  fn claims_match_strings_arrays_scopes_and_paths() {
    let c = claims(json!({
      "groups": ["muninn-admins", "staff"],
      "scope": "openid profile muninn:write",
      "scp": "read",
      "name": "Ann Admin",
      "realm_access": {"roles": ["reader"]},
      "http://example.com/is_root": true,
      "level": 3,
    }));
    assert!(claim_has(&c, "groups", "staff"));
    assert!(!claim_has(&c, "groups", "staf"));
    assert!(claim_has(&c, "scope", "muninn:write"));
    assert!(!claim_has(&c, "scope", "muninn"));
    assert!(claim_has(&c, "scp", "read"));
    // Only the scope claims are split into words.
    assert!(!claim_has(&c, "name", "Admin"));
    assert!(claim_has(&c, "name", "Ann Admin"));
    assert!(claim_has(&c, "realm_access.roles", "reader"));
    assert!(claim_has(&c, "http://example.com/is_root", "true"));
    assert!(claim_has(&c, "level", "3"));
    assert!(!claim_has(&c, "missing", ""));
    let rules = vec![
      Rule {
        claim: "groups".into(),
        value: "staff".into(),
        grant: Grant {
          role: Role::Read,
          collections: Collections::All,
        },
      },
      Rule {
        claim: "groups".into(),
        value: "nobody".into(),
        grant: Grant::admin(),
      },
    ];
    let g = grants(&rules, &c);
    assert_eq!(g.len(), 1);
    assert_eq!(g[0].role, Role::Read);
  }

  #[test]
  fn a_full_file_parses() {
    let jwks = json!({"keys": [{"kty": "OKP", "crv": "Ed25519",
      "x": "11qYAYKxCrfVS_7TyWQHOg7hcvPapiMlrwIaaPcHURo"}]});
    let p = parse(&format!(
      r#"
      [[key]]
      name = "ingest"
      sha256 = "{HASH}"
      role = "write"
      collections = ["docs", "images"]

      [[key]]
      name = "ops"
      sha256 = "sha256:{OTHER}"
      role = "admin"

      [[oidc]]
      issuer = "https://idp.example/application/o/muninn/"
      audience = "client-id"
      principal_claim = "preferred_username"
      [[oidc.rule]]
      claim = "groups"
      value = "muninn-admins"
      role = "admin"

      [[oidc]]
      issuer = "http://127.0.0.1:9000/"
      audience = ["a", "b"]
      jwks = '{jwks}'

      [proxy]
      trusted = ["10.0.0.0/8", "fd00::/8"]
      [[proxy.rule]]
      claim = "groups"
      value = "readers"
      role = "read"
      collections = ["docs"]

      [audit]
      health = true

      [metrics]
      per_principal = true
      "#
    ))
    .unwrap();
    assert_eq!(p.keys.len(), 2);
    assert_eq!(p.keys[0].principal.name, "ingest");
    assert_eq!(
      p.keys[0].principal.grants[0].collections,
      Collections::Only(vec!["docs".into(), "images".into()])
    );
    assert_eq!(p.keys[1].principal.grants[0], Grant::admin());
    assert_eq!(p.keys[1].hash[..2], [0x60, 0x30]);
    let i = &p.issuers[0];
    assert_eq!(i.principal_claim, "preferred_username");
    assert_eq!(
      i.source,
      KeySource::Discovery(
        "https://idp.example/application/o/muninn/.well-known/\
         openid-configuration"
          .into()
      )
    );
    assert_eq!(i.leeway, DEFAULT_LEEWAY);
    assert_eq!(i.rules[0].grant, Grant::admin());
    assert_eq!(p.issuers[1].audiences, ["a", "b"]);
    assert_eq!(p.issuers[1].principal_claim, "sub");
    assert!(matches!(p.issuers[1].source, KeySource::Static(_)));
    let proxy = p.proxy.as_ref().unwrap();
    assert_eq!(proxy.user_header, "x-authentik-username");
    assert_eq!(proxy.groups_header, "x-authentik-groups");
    assert_eq!(proxy.separator, "|");
    assert!(p.audit && p.audit_health && p.per_principal_metrics);
    // The second issuer has no rules.
    assert_eq!(p.warnings.len(), 1, "{:?}", p.warnings);
  }

  #[test]
  fn bad_files_say_what_is_wrong() {
    let key = |extra: &str| {
      format!(
        "[[key]]\nname = \"k\"\nsha256 = \"{HASH}\"\nrole = \"read\"\n{extra}"
      )
    };
    let oidc = |extra: &str| {
      format!("[[oidc]]\nissuer = \"https://idp.example/\"\n{extra}")
    };
    let cases = [
      ("[[key]]\nname = \"k\"\n".to_string(), "missing field"),
      (key("colour = \"red\""), "unknown field"),
      (key("collections = []"), "collections is empty"),
      (key("collections = [\"*\", \"docs\"]"), "list it alone"),
      (key("collections = [\"bad name\"]"), "not a collection name"),
      (key("").replace("read", "reader"), "unknown variant"),
      (key("").replace(HASH, "abc"), "64 hexadecimal"),
      (key("").replace(&HASH[..2], "zz"), "64 hexadecimal"),
      // 64 bytes, but a zero-width space (3 bytes) among them.
      (key("").replace(&HASH[61..], "\u{200b}"), "64 hexadecimal"),
      (
        key("").replace(HASH, &format!("\u{e9}\u{e9}{}", &HASH[4..])),
        "64 hexadecimal",
      ),
      (format!("{}\n{}", key(""), key("")), "same name"),
      (
        format!("{}\n{}", key(""), key("").replace("\"k\"", "\"j\"")),
        "same sha256",
      ),
      (oidc(""), "missing field `audience`"),
      (oidc("audience = []"), "audience must name"),
      (oidc("audience = \"\""), "audience must name"),
      (
        oidc("audience = \"a\"\nleeway_seconds = 3600"),
        "leeway_seconds is at most",
      ),
      (
        oidc("audience = \"a\"\nrefresh_seconds = 1"),
        "refresh_seconds is at least",
      ),
      (
        oidc("audience = \"a\"\njwks_uri = \"http://idp.example/k\""),
        "https://",
      ),
      (
        oidc("audience = \"a\"\njwks_uri = \"https://x/k\"\njwks = \"{}\""),
        "at most one",
      ),
      (oidc("audience = \"a\"\njwks = \"{}\""), "jwks:"),
      (
        oidc("audience = \"a\"\nca_file = \"/nonexistent/ca.pem\""),
        "ca.pem",
      ),
      (
        oidc("audience = \"a\"\nclient_cert = \"/nonexistent/c.pem\""),
        "both",
      ),
      (
        "[[oidc]]\nissuer = \"http://idp.example/\"\naudience = \"a\""
          .to_string(),
        "https://",
      ),
      (
        format!("{}\n{}", oidc("audience = \"a\""), oidc("audience = \"b\"")),
        "listed twice",
      ),
      ("[proxy]\ntrusted = []".to_string(), "trusted must list"),
      (
        "[proxy]\ntrusted = [\"10.0.0.0/8\"]\nsecret_header = \"X-S\""
          .to_string(),
        "together",
      ),
      (
        format!(
          "[proxy]\ntrusted = [\"10.0.0.0/8\"]\nsecret_header = \"a b\"\n\
           secret_sha256 = \"{HASH}\""
        ),
        "not a valid header name",
      ),
      (
        oidc(
          "audience = \"a\"\nrefresh_seconds = 600\nmax_key_age_seconds = 60",
        ),
        "max_key_age_seconds is at least",
      ),
      (
        "[proxy]\ntrusted = [\"10.0.0.1/8\"]".to_string(),
        "bits set",
      ),
      (
        "[proxy]\ntrusted = [\"10.0.0.0/8\"]\nuser_header = \"a b\""
          .to_string(),
        "not a valid header name",
      ),
      (
        "[proxy]\ntrusted = [\"10.0.0.0/8\"]\ngroups_separator = \"\""
          .to_string(),
        "groups_separator is empty",
      ),
      (
        "[proxy]\ntrusted = [\"10.0.0.0/8\"]\n[[proxy.rule]]\nclaim = \
         \"email\"\nvalue = \"x\"\nrole = \"read\""
          .to_string(),
        "\"groups\" or \"username\"",
      ),
      ("[audit]\nenable = true".to_string(), "unknown field"),
      ("this is not toml".to_string(), "expected"),
    ];
    for (text, want) in cases {
      let e = parse(&text).expect_err(&text);
      assert!(e.contains(want), "{text}\n=> {e}\n(wanted {want:?})");
    }
  }

  #[test]
  fn empty_and_risky_files_warn() {
    let p = parse("").unwrap();
    assert!(p.warnings[0].contains("every request"), "{:?}", p.warnings);
    assert!(p.audit && !p.audit_health && !p.per_principal_metrics);
    let p = parse("[proxy]\ntrusted = [\"0.0.0.0/0\"]").unwrap();
    assert!(p.warnings.iter().any(|w| w.contains("anyone")));
  }

  /// The annotated example of the documentation loads, without warnings.
  #[test]
  fn the_documented_example_loads() {
    let text = include_str!("../../../../docs/access.example.toml");
    let p = parse(text).unwrap();
    assert_eq!(p.keys.len(), 2);
    assert_eq!(p.issuers.len(), 1);
    assert_eq!(p.issuers[0].rules.len(), 3);
    assert_eq!(p.issuers[0].principal_claim, "preferred_username");
    let proxy = p.proxy.as_ref().unwrap();
    assert_eq!(proxy.trusted.len(), 2);
    assert_eq!(proxy.rules.len(), 2);
    assert!(p.audit && !p.audit_health && !p.per_principal_metrics);
    assert!(p.warnings.is_empty(), "{:?}", p.warnings);
  }

  #[test]
  fn urls_that_may_be_fetched() {
    for ok in [
      "https://idp.example/",
      "http://localhost:8080/x",
      "http://127.0.0.1/",
      "http://[::1]:9/",
    ] {
      assert!(fetchable_url(ok), "{ok}");
    }
    for bad in [
      "http://idp.example/",
      "http://10.0.0.1/",
      "ftp://x",
      "https://",
      "http://localhost.evil.example/",
      "http://[::1]@evil.example/",
      "http://127.0.0.1:80@evil.example/",
      "https://user@idp.example/",
      "https://user:pw@idp.example/jwks",
      "https://idp.example/a b",
      "https://idp.example/\u{7f}",
      "http://127.0.0.1\\@evil.example/",
      "https:///path",
    ] {
      assert!(!fetchable_url(bad), "{bad}");
    }
    assert_eq!(
      discovery_url("https://a/b/"),
      "https://a/b/.well-known/openid-configuration"
    );
  }
}
