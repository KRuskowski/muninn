//! An identity provider's signing keys: found through its discovery
//! document (`/.well-known/openid-configuration` names the `jwks_uri`),
//! cached, fetched again periodically and when a token names a key id the
//! cache does not have (key rotation), at most once per
//! [`MIN_REFETCH`](super::policy::MIN_REFETCH) per provider. A failed
//! fetch keeps the keys there are.

use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

use serde_json::Value;

use super::jwt::{self, Jwk, TokenError};
use super::policy::{Issuer, KeySource, fetchable_url};
use crate::client::{HttpClient, TlsClientConfig};

/// Longest wait for one document.
pub(crate) const FETCH_TIMEOUT: Duration = Duration::from_secs(10);
/// Largest document accepted.
pub(crate) const MAX_DOCUMENT: usize = 1 << 20;

/// The future of a [`Fetch::get`].
pub(crate) type FetchFuture<'a> =
  Pin<Box<dyn Future<Output = Result<Vec<u8>, String>> + Send + 'a>>;

/// Gets a document over HTTP(S). Behind a trait so that tests serve keys
/// without a network. Unwind-safe so that the server's settings, which
/// hold one, stay unwind-safe as before.
pub(crate) trait Fetch:
  Send + Sync + std::panic::UnwindSafe + std::panic::RefUnwindSafe
{
  /// The body of a `GET url` answered with 2xx, at most
  /// [`MAX_DOCUMENT`] bytes, with `tls` for an https URL.
  fn get<'a>(
    &'a self,
    url: &'a str,
    tls: &'a TlsClientConfig,
  ) -> FetchFuture<'a>;
}

/// Longest wait to connect and complete the TLS handshake.
pub(crate) const CONNECT_TIMEOUT: Duration = Duration::from_secs(5);

/// The real fetcher: [`crate::client::HttpClient`] in the blocking pool.
/// URLs are checked again here ([`fetchable_url`]: the client's own
/// parser, https unless the host is this machine, no user part), so no
/// path around the checks of the access file reaches the network.
pub(crate) struct HttpFetch;

impl Fetch for HttpFetch {
  fn get<'a>(
    &'a self,
    url: &'a str,
    tls: &'a TlsClientConfig,
  ) -> FetchFuture<'a> {
    Box::pin(async move {
      if !fetchable_url(url) {
        return Err(format!(
          "{url:?} is not fetched: keys come only from https:// URLs \
           (http:// only on this machine), without a user part"
        ));
      }
      let (owned, tls) = (url.to_string(), tls.clone());
      tokio::task::spawn_blocking(move || {
        let url = owned;
        // Built for each fetch (about once an hour): a renewed CA file is
        // picked up.
        let client = HttpClient::new(tls)
          .connect_timeout(CONNECT_TIMEOUT)
          .timeout(Some(FETCH_TIMEOUT))
          .max_response_bytes(MAX_DOCUMENT);
        let r = client
          .request("GET", &url, &[("Accept", "application/json")], None)
          .map_err(|e| e.to_string())?;
        if !(200..300).contains(&r.status) {
          return Err(format!("{url}: the server answered {}", r.status));
        }
        Ok(r.body)
      })
      .await
      .map_err(|e| format!("fetching {url}: {e}"))?
    })
  }
}

#[derive(Default)]
struct Times {
  /// The last successful fetch.
  fetched: Option<Instant>,
  /// The last attempt, successful or not.
  attempted: Option<Instant>,
  last_error: Option<String>,
  /// A background refresh is running.
  refreshing: bool,
  /// The keys were dropped for age (logged once until a fetch succeeds).
  expired: bool,
}

/// The cached keys of one provider.
#[derive(Default)]
pub(crate) struct IssuerKeys {
  keys: RwLock<Option<Arc<Vec<Jwk>>>>,
  times: Mutex<Times>,
  /// Serialises fetches.
  fetching: tokio::sync::Mutex<()>,
}

/// Why `get` is asked for keys.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Want {
  /// Any keys will do (fetch if there are none, refresh if stale).
  Current,
  /// The token names a key the cache does not have: fetch again unless
  /// that happened less than `min_refetch` ago.
  Newer,
}

async fn fetch_json(
  fetch: &dyn Fetch,
  url: &str,
  tls: &TlsClientConfig,
) -> Result<Vec<u8>, String> {
  // A little longer than the client's own limit, which names the cause.
  let limit = FETCH_TIMEOUT + Duration::from_secs(2);
  match tokio::time::timeout(limit, fetch.get(url, tls)).await {
    Ok(Ok(b)) if b.len() > MAX_DOCUMENT => {
      Err(format!("{url}: the document is larger than 1 MiB"))
    }
    Ok(r) => r,
    Err(_) => Err(format!("{url}: no answer within {FETCH_TIMEOUT:?}")),
  }
}

/// Fetches the key set of `iss` (through its discovery document unless the
/// key set's URL is configured).
pub(crate) async fn fetch_keys(
  iss: &Issuer,
  fetch: &dyn Fetch,
) -> Result<Vec<Jwk>, String> {
  let jwks_uri = match &iss.source {
    KeySource::Static(k) => return Ok(k.to_vec()),
    KeySource::JwksUri(u) => u.clone(),
    KeySource::Discovery(u) => {
      let doc = fetch_json(fetch, u, &iss.tls).await?;
      let v: Value = serde_json::from_slice(&doc)
        .map_err(|e| format!("{u}: the discovery document is not JSON: {e}"))?;
      // OpenID Connect Discovery 1.0, section 4.3: the document must name
      // exactly the issuer it was fetched for.
      match v.get("issuer") {
        Some(Value::String(s)) if *s == iss.issuer => {}
        other => {
          return Err(format!(
            "{u}: the discovery document names issuer {}, not {:?}; set \
             issuer to the provider's issuer exactly",
            other.map_or("none".to_string(), Value::to_string),
            iss.issuer
          ));
        }
      }
      let Some(Value::String(j)) = v.get("jwks_uri") else {
        return Err(format!("{u}: the discovery document has no jwks_uri"));
      };
      if !fetchable_url(j) {
        return Err(format!(
          "{u}: jwks_uri {j:?} is not an https:// URL (http:// only for \
           localhost)"
        ));
      }
      j.clone()
    }
  };
  let body = fetch_json(fetch, &jwks_uri, &iss.tls).await?;
  let (keys, notes) =
    jwt::parse_jwks(&body).map_err(|e| format!("{jwks_uri}: {e}"))?;
  for n in notes {
    tracing::warn!("{jwks_uri}: {n} (left out)");
  }
  Ok(keys)
}

impl IssuerKeys {
  fn current(&self) -> Option<Arc<Vec<Jwk>>> {
    self.keys.read().unwrap_or_else(|e| e.into_inner()).clone()
  }

  /// The keys, unless the last successful fetch is older than
  /// `max_key_age` (then they are not trusted any more: the provider may
  /// have withdrawn a key long ago).
  fn usable(&self, iss: &Issuer) -> Option<Arc<Vec<Jwk>>> {
    let keys = self.current()?;
    let mut t = self.times();
    if t.fetched.is_some_and(|f| f.elapsed() < iss.max_key_age) {
      return Some(keys);
    }
    if !t.expired {
      t.expired = true;
      tracing::error!(
        "the keys of {} could not be refreshed for {:?} (max_key_age_seconds): \
         its tokens are refused until it answers again",
        iss.issuer,
        iss.max_key_age
      );
    }
    None
  }

  /// Why the last fetch failed, if it did.
  #[cfg(test)]
  pub(crate) fn last_error(&self) -> Option<String> {
    self.times().last_error.clone()
  }

  fn times(&self) -> std::sync::MutexGuard<'_, Times> {
    self.times.lock().unwrap_or_else(|e| e.into_inner())
  }

  /// One fetch, unless another task attempted one since `since`.
  async fn refresh(&self, iss: &Issuer, fetch: &dyn Fetch, since: Instant) {
    let _one = self.fetching.lock().await;
    if self.times().attempted.is_some_and(|t| t > since) {
      return;
    }
    self.times().attempted = Some(Instant::now());
    let r = fetch_keys(iss, fetch).await;
    let mut t = self.times();
    match r {
      Ok(keys) => {
        let n = keys.len();
        *self.keys.write().unwrap_or_else(|e| e.into_inner()) =
          Some(Arc::new(keys));
        t.fetched = Some(Instant::now());
        t.expired = false;
        if t.last_error.take().is_some() {
          tracing::info!("keys of {} available again ({n} keys)", iss.issuer);
        } else {
          tracing::debug!("fetched {n} keys of {}", iss.issuer);
        }
      }
      Err(e) => {
        tracing::warn!("fetching the keys of {}: {e}", iss.issuer);
        t.last_error = Some(e);
      }
    }
  }

  /// The keys of `iss` (see [`Want`]). Stale keys are refreshed in the
  /// background; without any keys, or for [`Want::Newer`], the request
  /// waits for the fetch.
  pub(crate) async fn get(
    self: &Arc<Self>,
    iss: &Arc<Issuer>,
    fetch: &Arc<dyn Fetch>,
    want: Want,
  ) -> Result<Arc<Vec<Jwk>>, TokenError> {
    if let KeySource::Static(k) = &iss.source {
      return Ok(k.clone());
    }
    let now = Instant::now();
    let keys = self.usable(iss);
    let (fresh, may_try, refreshing) = {
      let t = self.times();
      (
        t.fetched.is_some_and(|f| now - f < iss.refresh),
        t.attempted.is_none_or(|a| now - a >= iss.min_refetch),
        t.refreshing,
      )
    };
    match (keys, want) {
      (Some(k), Want::Current) if fresh || !may_try => Ok(k),
      (Some(k), Want::Current) => {
        if !refreshing {
          self.times().refreshing = true;
          let (me, iss, fetch) = (self.clone(), iss.clone(), fetch.clone());
          tokio::spawn(async move {
            me.refresh(&iss, &*fetch, now).await;
            me.times().refreshing = false;
          });
        }
        Ok(k)
      }
      (Some(k), Want::Newer) if !may_try => Ok(k),
      (None, _) if !may_try => Err(TokenError::Keys(
        self
          .times()
          .last_error
          .clone()
          .unwrap_or_else(|| "a fetch is in progress".into()),
      )),
      (_, _) => {
        self.refresh(iss, &**fetch, now).await;
        self.usable(iss).ok_or_else(|| {
          TokenError::Keys(
            self
              .times()
              .last_error
              .clone()
              .unwrap_or_else(|| "no keys".into()),
          )
        })
      }
    }
  }
}

#[cfg(test)]
pub(crate) mod tests {
  use super::*;
  use crate::auth::testkit::{self, Signer};
  use std::collections::HashMap;
  use std::sync::atomic::{AtomicUsize, Ordering};

  /// Serves fixed documents by URL and counts requests.
  #[derive(Default)]
  pub(crate) struct FakeFetch {
    pub docs: Mutex<HashMap<String, Result<Vec<u8>, String>>>,
    pub calls: AtomicUsize,
  }

  impl FakeFetch {
    pub(crate) fn set(&self, url: &str, body: Result<String, String>) {
      self
        .docs
        .lock()
        .unwrap()
        .insert(url.into(), body.map(String::into_bytes));
    }

    pub(crate) fn calls(&self) -> usize {
      self.calls.load(Ordering::SeqCst)
    }

    /// Serves a provider at `issuer` with discovery and the key set of
    /// `signers`.
    pub(crate) fn provider(&self, issuer: &str, signers: &[&Signer]) {
      let jwks = format!("{}/jwks/", issuer.trim_end_matches('/'));
      self.set(
        &crate::auth::policy::discovery_url(issuer),
        Ok(serde_json::json!({"issuer": issuer, "jwks_uri": jwks}).to_string()),
      );
      self.set(&jwks, Ok(testkit::jwks(signers)));
    }
  }

  impl Fetch for FakeFetch {
    fn get<'a>(
      &'a self,
      url: &'a str,
      _tls: &'a TlsClientConfig,
    ) -> FetchFuture<'a> {
      self.calls.fetch_add(1, Ordering::SeqCst);
      let r = self
        .docs
        .lock()
        .unwrap()
        .get(url)
        .cloned()
        .unwrap_or_else(|| Err(format!("{url}: 404")));
      Box::pin(async move { r })
    }
  }

  fn issuer(min_refetch: Duration) -> Arc<Issuer> {
    let iss = "https://idp.example/app/";
    Arc::new(Issuer {
      issuer: iss.into(),
      audiences: vec!["muninn".into()],
      principal_claim: "sub".into(),
      leeway: Duration::from_secs(60),
      source: KeySource::Discovery(crate::auth::policy::discovery_url(iss)),
      refresh: Duration::from_secs(3600),
      min_refetch,
      max_key_age: Duration::from_secs(4 * 3600),
      tls: TlsClientConfig::default(),
      rules: Vec::new(),
      scopes: Vec::new(),
    })
  }

  #[tokio::test]
  async fn discovery_then_cache_then_rate_limited_refetch() {
    let fake = Arc::new(FakeFetch::default());
    let a = Signer::eddsa("a");
    let b = Signer::es256("b");
    fake.provider("https://idp.example/app/", &[&a]);
    let fetch: Arc<dyn Fetch> = fake.clone();
    let iss = issuer(Duration::from_secs(3600));
    let keys = Arc::new(IssuerKeys::default());
    let k = keys.get(&iss, &fetch, Want::Current).await.unwrap();
    assert_eq!(k.len(), 1);
    assert_eq!(fake.calls(), 2, "discovery and key set");
    keys.get(&iss, &fetch, Want::Current).await.unwrap();
    assert_eq!(fake.calls(), 2, "cached");
    // The provider rotates to key b; a token naming b asks for newer
    // keys, but the last fetch was just now: no fetch.
    fake.provider("https://idp.example/app/", &[&a, &b]);
    let k = keys.get(&iss, &fetch, Want::Newer).await.unwrap();
    assert_eq!((k.len(), fake.calls()), (1, 2));
  }

  #[tokio::test]
  async fn unknown_key_ids_fetch_again_after_the_minimum_interval() {
    let fake = Arc::new(FakeFetch::default());
    let a = Signer::eddsa("a");
    let b = Signer::es256("b");
    fake.provider("https://idp.example/app/", &[&a]);
    let fetch: Arc<dyn Fetch> = fake.clone();
    let iss = issuer(Duration::ZERO);
    let keys = Arc::new(IssuerKeys::default());
    keys.get(&iss, &fetch, Want::Current).await.unwrap();
    fake.provider("https://idp.example/app/", &[&a, &b]);
    let k = keys.get(&iss, &fetch, Want::Newer).await.unwrap();
    assert_eq!(k.len(), 2);
    assert_eq!(fake.calls(), 4);
  }

  #[tokio::test]
  async fn failures_keep_old_keys_and_are_not_retried_at_once() {
    let fake = Arc::new(FakeFetch::default());
    let a = Signer::eddsa("a");
    let fetch: Arc<dyn Fetch> = fake.clone();
    let iss = issuer(Duration::from_secs(3600));
    let keys = Arc::new(IssuerKeys::default());
    // Provider down: an error naming the URL, and no second attempt
    // within the minimum interval.
    let e = keys.get(&iss, &fetch, Want::Current).await.unwrap_err();
    assert!(e.to_string().contains("404"), "{e}");
    let e = keys.get(&iss, &fetch, Want::Newer).await.unwrap_err();
    assert!(e.to_string().contains("404"), "{e}");
    assert_eq!(fake.calls(), 1);
    // With keys cached, a failed refetch keeps them.
    let iss = issuer(Duration::ZERO);
    let keys = Arc::new(IssuerKeys::default());
    fake.provider("https://idp.example/app/", &[&a]);
    keys.get(&iss, &fetch, Want::Current).await.unwrap();
    fake.set(
      "https://idp.example/app/jwks/",
      Err("connection refused".into()),
    );
    let k = keys.get(&iss, &fetch, Want::Newer).await.unwrap();
    assert_eq!(k.len(), 1);
  }

  /// Keys that could not be refreshed for `max_key_age` are not used:
  /// tokens are refused (fail closed) until the provider answers again.
  #[tokio::test]
  async fn keys_too_old_to_trust_are_dropped() {
    let fake = Arc::new(FakeFetch::default());
    let a = Signer::eddsa("a");
    fake.provider("https://idp.example/app/", &[&a]);
    let fetch: Arc<dyn Fetch> = fake.clone();
    let mut iss = issuer(Duration::ZERO);
    Arc::get_mut(&mut iss).unwrap().max_key_age = Duration::from_millis(300);
    let keys = Arc::new(IssuerKeys::default());
    keys.get(&iss, &fetch, Want::Current).await.unwrap();
    fake.set("https://idp.example/app/jwks/", Err("unreachable".into()));
    // Younger than the maximum age: a failed refetch keeps them.
    let k = keys.get(&iss, &fetch, Want::Newer).await.unwrap();
    assert_eq!(k.len(), 1);
    tokio::time::sleep(Duration::from_millis(400)).await;
    let e = keys.get(&iss, &fetch, Want::Current).await.unwrap_err();
    assert!(matches!(e, TokenError::Keys(_)), "{e}");
    // The provider is back: keys again.
    fake.provider("https://idp.example/app/", &[&a]);
    keys.get(&iss, &fetch, Want::Current).await.unwrap();
  }

  #[tokio::test]
  async fn discovery_must_name_the_issuer_and_an_https_key_set() {
    let fake = Arc::new(FakeFetch::default());
    let fetch: Arc<dyn Fetch> = fake.clone();
    let iss = issuer(Duration::ZERO);
    let url = crate::auth::policy::discovery_url(&iss.issuer);
    for (doc, want) in [
      (
        r#"{"issuer": "https://evil.example/", "jwks_uri": "https://x/"}"#,
        "names issuer",
      ),
      (r#"{"issuer": "https://idp.example/app/"}"#, "no jwks_uri"),
      (
        r#"{"issuer": "https://idp.example/app/",
            "jwks_uri": "http://idp.example/jwks"}"#,
        "not an https",
      ),
      ("<html>", "not JSON"),
    ] {
      fake.set(&url, Ok(doc.into()));
      let e = fetch_keys(&iss, &*fetch).await.unwrap_err();
      assert!(e.contains(want), "{doc}: {e}");
    }
  }

  /// The real fetcher refuses what the access file would refuse, before
  /// any connection.
  #[tokio::test]
  async fn the_real_fetcher_checks_urls_first() {
    let tls = TlsClientConfig::default();
    for url in [
      "http://idp.example/jwks",
      "http://[::1]@evil.example/",
      "https://user@idp.example/",
      "ftp://idp.example/",
    ] {
      let e = HttpFetch.get(url, &tls).await.unwrap_err();
      assert!(e.contains("is not fetched"), "{url}: {e}");
    }
  }
}
