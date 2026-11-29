//! JSON Web Tokens signed by an identity provider (RFC 7515, 7517, 7519):
//! parsing, signature verification against a JSON Web Key set, and the
//! checks of issuer, audience and validity times.
//!
//! Only asymmetric algorithms are accepted, each tied to the one key type
//! it needs, so a token can never choose how it is verified: RS256 and
//! PS256 need an RSA key, ES256 a P-256 key, EdDSA an Ed25519 key. `none`
//! and the HMAC algorithms (HS256 and the like) are always refused: with
//! HMAC, whoever can verify a token can also forge one. Header parameters
//! that point at keys (`jku`, `x5u`, `jwk`, `x5c`) are never used; keys
//! come only from the configured provider.
//!
//! The cryptography is `ring`'s; this module decodes and selects. Input of
//! any shape is an error, never a panic (see the fuzz target `auth`).

use ring::signature::{self, RsaPublicKeyComponents, UnparsedPublicKey};
use serde_json::{Map, Value};

/// Longest token accepted, in bytes.
pub(crate) const MAX_TOKEN_LEN: usize = 32 << 10;

/// A signature algorithm muninn verifies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Alg {
  /// RSASSA-PKCS1-v1_5 with SHA-256.
  Rs256,
  /// RSASSA-PSS with SHA-256.
  Ps256,
  /// ECDSA on P-256 with SHA-256.
  Es256,
  /// Ed25519.
  EdDsa,
}

impl Alg {
  /// The algorithm named `s`, or why it is refused.
  pub(crate) fn parse(s: &str) -> Result<Alg, TokenError> {
    match s {
      "RS256" => Ok(Alg::Rs256),
      "PS256" => Ok(Alg::Ps256),
      "ES256" => Ok(Alg::Es256),
      "EdDSA" => Ok(Alg::EdDsa),
      "none" => Err(TokenError::Alg(
        "the token is not signed (alg \"none\"); unsigned tokens are never \
         accepted"
          .into(),
      )),
      s if s.starts_with("HS") => Err(TokenError::Alg(format!(
        "the token is signed with a shared secret ({s}), which is never \
         accepted; configure the identity provider to sign with an RSA, EC \
         or Ed25519 key"
      ))),
      s => Err(TokenError::Alg(format!(
        "signature algorithm {s:?} is not supported; use RS256, PS256, \
         ES256 or EdDSA"
      ))),
    }
  }

  /// The JOSE name.
  pub(crate) fn name(self) -> &'static str {
    match self {
      Alg::Rs256 => "RS256",
      Alg::Ps256 => "PS256",
      Alg::Es256 => "ES256",
      Alg::EdDsa => "EdDSA",
    }
  }
}

/// Why a token was refused. The messages never contain the token.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum TokenError {
  /// Not a well-formed signed JWT.
  Malformed(String),
  /// An algorithm that is refused or unsupported.
  Alg(String),
  /// No key with the token's key id (or, without one, none that fits its
  /// algorithm): the provider may have rotated its keys.
  UnknownKey(Option<String>),
  /// The key named by the token cannot verify its algorithm.
  KeyMismatch(String),
  /// The signature does not verify.
  BadSignature,
  /// Issued by another issuer than the one configured.
  Issuer(String),
  /// None of the token's audiences is configured.
  Audience,
  /// Past its `exp`.
  Expired,
  /// Before its `nbf`.
  NotYetValid,
  /// Its `iat` lies in the future.
  IssuedInFuture,
  /// A claim that must be there is missing or not of the right type.
  Claim(String),
  /// The provider's keys are not available.
  Keys(String),
}

impl std::fmt::Display for TokenError {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    match self {
      Self::Malformed(m) => write!(f, "malformed token: {m}"),
      Self::Alg(m) => f.write_str(m),
      Self::UnknownKey(Some(kid)) => write!(
        f,
        "the token is signed with key {kid:?}, which the identity provider \
         does not publish"
      ),
      Self::UnknownKey(None) => f.write_str(
        "the identity provider publishes no key for the token's algorithm",
      ),
      Self::KeyMismatch(m) => f.write_str(m),
      Self::BadSignature => f.write_str("the token's signature is not valid"),
      Self::Issuer(m) => f.write_str(m),
      Self::Audience => f.write_str(
        "the token is not meant for this server (its audience is not \
         configured)",
      ),
      Self::Expired => f.write_str("the token has expired"),
      Self::NotYetValid => f.write_str("the token is not valid yet"),
      Self::IssuedInFuture => {
        f.write_str("the token's issue time lies in the future")
      }
      Self::Claim(m) => f.write_str(m),
      Self::Keys(m) => {
        write!(f, "the identity provider's keys are not available: {m}")
      }
    }
  }
}

// ---------------------------------------------------------------------
// base64url (RFC 4648 section 5, without padding)
// ---------------------------------------------------------------------

const B64URL: &[u8; 64] =
  b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";

/// Decodes unpadded base64url. Refuses padding, other characters, and
/// non-canonical encodings (unused low bits set), so that every byte
/// string has exactly one accepted encoding.
pub(crate) fn b64url_decode(s: &[u8]) -> Option<Vec<u8>> {
  if s.len() % 4 == 1 {
    return None;
  }
  let mut out = Vec::with_capacity(s.len() / 4 * 3 + 2);
  let mut acc = 0u32;
  let mut bits = 0u32;
  for &c in s {
    let v = match c {
      b'A'..=b'Z' => c - b'A',
      b'a'..=b'z' => c - b'a' + 26,
      b'0'..=b'9' => c - b'0' + 52,
      b'-' => 62,
      b'_' => 63,
      _ => return None,
    };
    acc = (acc << 6) | u32::from(v);
    bits += 6;
    if bits >= 8 {
      bits -= 8;
      out.push((acc >> bits) as u8);
      acc &= (1 << bits) - 1;
    }
  }
  (acc == 0).then_some(out)
}

/// Encodes unpadded base64url.
pub(crate) fn b64url_encode(b: &[u8]) -> String {
  let mut out = String::with_capacity(b.len().div_ceil(3) * 4);
  for chunk in b.chunks(3) {
    let byte = |i: usize| u32::from(chunk.get(i).copied().unwrap_or(0));
    let n = byte(0) << 16 | byte(1) << 8 | byte(2);
    for i in 0..=chunk.len() {
      out.push(B64URL[(n >> (18 - 6 * i)) as usize & 63] as char);
    }
  }
  out
}

// ---------------------------------------------------------------------
// JSON Web Keys
// ---------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
enum KeyData {
  /// Modulus and exponent, big-endian without leading zeros.
  Rsa { n: Vec<u8>, e: Vec<u8> },
  /// The uncompressed point `04 || x || y`.
  P256(Vec<u8>),
  /// The 32-byte public key.
  Ed25519(Vec<u8>),
}

/// A public key from a JWK set that can verify signatures.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Jwk {
  /// The key id (`kid`).
  pub kid: Option<String>,
  key: KeyData,
  /// The `alg` the key is restricted to, if it names one.
  alg: Option<Alg>,
}

impl Jwk {
  /// Whether this key may verify `alg`: the key type fits the algorithm,
  /// and the key's own `alg`, if it has one, is `alg`.
  pub(crate) fn fits(&self, alg: Alg) -> bool {
    let kind = matches!(
      (&self.key, alg),
      (KeyData::Rsa { .. }, Alg::Rs256 | Alg::Ps256)
        | (KeyData::P256(_), Alg::Es256)
        | (KeyData::Ed25519(_), Alg::EdDsa)
    );
    kind && self.alg.is_none_or(|a| a == alg)
  }

  /// Whether `sig` is a valid `alg` signature of `msg` by this key. False
  /// if the key does not fit `alg`.
  pub(crate) fn verify(&self, alg: Alg, msg: &[u8], sig: &[u8]) -> bool {
    if !self.fits(alg) {
      return false;
    }
    match (&self.key, alg) {
      (KeyData::Rsa { n, e }, Alg::Rs256) => RsaPublicKeyComponents { n, e }
        .verify(&signature::RSA_PKCS1_2048_8192_SHA256, msg, sig)
        .is_ok(),
      (KeyData::Rsa { n, e }, Alg::Ps256) => RsaPublicKeyComponents { n, e }
        .verify(&signature::RSA_PSS_2048_8192_SHA256, msg, sig)
        .is_ok(),
      (KeyData::P256(p), Alg::Es256) => {
        UnparsedPublicKey::new(&signature::ECDSA_P256_SHA256_FIXED, p)
          .verify(msg, sig)
          .is_ok()
      }
      (KeyData::Ed25519(x), Alg::EdDsa) => {
        UnparsedPublicKey::new(&signature::ED25519, x)
          .verify(msg, sig)
          .is_ok()
      }
      _ => false,
    }
  }
}

/// A base64url member of a JWK.
fn b64_member(k: &Map<String, Value>, name: &str) -> Result<Vec<u8>, String> {
  match k.get(name) {
    Some(Value::String(s)) => b64url_decode(s.as_bytes())
      .ok_or_else(|| format!("\"{name}\" is not base64url")),
    Some(_) => Err(format!("\"{name}\" is not a string")),
    None => Err(format!("\"{name}\" is missing")),
  }
}

fn strip_zeros(mut v: Vec<u8>) -> Vec<u8> {
  let z = v.iter().take_while(|&&b| b == 0).count();
  v.drain(..z);
  v
}

/// Parses one JWK. `Ok(None)`: a well-formed key muninn does not use
/// (encryption keys, symmetric keys, other curves and algorithms).
fn parse_jwk(v: &Value) -> Result<Option<Jwk>, String> {
  let Value::Object(k) = v else {
    return Err("a key is not a JSON object".into());
  };
  let text = |name: &str| -> Result<Option<&str>, String> {
    match k.get(name) {
      None => Ok(None),
      Some(Value::String(s)) => Ok(Some(s)),
      Some(_) => Err(format!("\"{name}\" is not a string")),
    }
  };
  if text("use")?.is_some_and(|u| u != "sig") {
    return Ok(None);
  }
  if let Some(ops) = k.get("key_ops") {
    let Value::Array(ops) = ops else {
      return Err("\"key_ops\" is not an array".into());
    };
    if !ops.iter().any(|o| o == "verify") {
      return Ok(None);
    }
  }
  let alg = match text("alg")? {
    None => None,
    Some(a) => match Alg::parse(a) {
      Ok(a) => Some(a),
      Err(_) => return Ok(None),
    },
  };
  let kid = text("kid")?.map(String::from);
  let key = match text("kty")? {
    Some("RSA") => {
      let n = strip_zeros(b64_member(k, "n")?);
      let e = strip_zeros(b64_member(k, "e")?);
      if n.is_empty() || e.is_empty() {
        return Err("RSA modulus or exponent is zero".into());
      }
      KeyData::Rsa { n, e }
    }
    Some("EC") => {
      if text("crv")? != Some("P-256") {
        return Ok(None);
      }
      let x = b64_member(k, "x")?;
      let y = b64_member(k, "y")?;
      if x.len() != 32 || y.len() != 32 {
        return Err("P-256 coordinates must be 32 bytes each".into());
      }
      let mut p = Vec::with_capacity(65);
      p.push(4);
      p.extend_from_slice(&x);
      p.extend_from_slice(&y);
      KeyData::P256(p)
    }
    Some("OKP") => {
      if text("crv")? != Some("Ed25519") {
        return Ok(None);
      }
      let x = b64_member(k, "x")?;
      if x.len() != 32 {
        return Err("an Ed25519 key must be 32 bytes".into());
      }
      KeyData::Ed25519(x)
    }
    Some(_) => return Ok(None),
    None => return Err("\"kty\" is missing".into()),
  };
  let jwk = Jwk { kid, key, alg };
  // A key restricted to an algorithm of another key type is unusable.
  if let Some(a) = alg
    && !jwk.fits(a)
  {
    return Err(format!("the key type does not fit its alg {}", a.name()));
  }
  Ok(Some(jwk))
}

/// Parses a JWK set (`{"keys": [...]}`). Keys muninn does not use are
/// left out; keys that are malformed are left out and described in the
/// second value. Fails if the document is not a JWK set or no usable key
/// is left.
pub(crate) fn parse_jwks(
  bytes: &[u8],
) -> Result<(Vec<Jwk>, Vec<String>), String> {
  let v: Value = serde_json::from_slice(bytes)
    .map_err(|e| format!("the key set is not JSON: {e}"))?;
  let Some(Value::Array(keys)) = v.get("keys") else {
    return Err("the key set has no \"keys\" array".into());
  };
  let mut out = Vec::new();
  let mut notes = Vec::new();
  for (i, k) in keys.iter().enumerate() {
    match parse_jwk(k) {
      Ok(Some(k)) => out.push(k),
      Ok(None) => {}
      Err(e) => notes.push(format!("key {i}: {e}")),
    }
  }
  if out.is_empty() {
    let mut m = "the key set holds no RSA, P-256 or Ed25519 signing key".into();
    if !notes.is_empty() {
      m = format!("{m} ({})", notes.join("; "));
    }
    return Err(m);
  }
  Ok((out, notes))
}

// ---------------------------------------------------------------------
// Tokens
// ---------------------------------------------------------------------

/// A decoded, not yet verified token.
#[derive(Debug)]
pub(crate) struct Token<'a> {
  /// The signature algorithm.
  pub alg: Alg,
  /// The key id, if the header names one.
  pub kid: Option<String>,
  /// The payload.
  pub claims: Map<String, Value>,
  /// `header.payload`, the signed bytes.
  signing_input: &'a [u8],
  signature: Vec<u8>,
}

/// Whether `s` has the shape of a signed JWT (three dot-separated parts),
/// as opposed to an API key.
pub(crate) fn looks_like_jwt(s: &str) -> bool {
  s.bytes().filter(|&b| b == b'.').count() == 2
}

fn json_object(
  part: &str,
  what: &str,
) -> Result<Map<String, Value>, TokenError> {
  let bytes = b64url_decode(part.as_bytes()).ok_or_else(|| {
    TokenError::Malformed(format!("the {what} is not base64url"))
  })?;
  match serde_json::from_slice(&bytes) {
    Ok(Value::Object(m)) => Ok(m),
    Ok(_) => Err(TokenError::Malformed(format!(
      "the {what} is not a JSON object"
    ))),
    Err(e) => Err(TokenError::Malformed(format!(
      "the {what} is not JSON: {e}"
    ))),
  }
}

/// Splits and decodes a compact JWS. Checks the form and the algorithm,
/// nothing else.
pub(crate) fn decode(token: &str) -> Result<Token<'_>, TokenError> {
  if token.len() > MAX_TOKEN_LEN {
    return Err(TokenError::Malformed(format!(
      "longer than {} KiB",
      MAX_TOKEN_LEN >> 10
    )));
  }
  let parts: Vec<&str> = token.splitn(6, '.').collect();
  let [h, p, s] = parts[..] else {
    return Err(TokenError::Malformed(if parts.len() == 5 {
      "encrypted tokens (JWE) are not supported; turn token encryption off \
       at the identity provider"
        .into()
    } else {
      "a signed token has three parts separated by dots".into()
    }));
  };
  let header = json_object(h, "header")?;
  let alg = match header.get("alg") {
    Some(Value::String(a)) => Alg::parse(a)?,
    _ => {
      return Err(TokenError::Malformed(
        "the header has no \"alg\" string".into(),
      ));
    }
  };
  if header.contains_key("crit") {
    return Err(TokenError::Malformed(
      "critical header extensions (\"crit\") are not supported".into(),
    ));
  }
  let kid = match header.get("kid") {
    None => None,
    Some(Value::String(k)) => Some(k.clone()),
    Some(_) => {
      return Err(TokenError::Malformed("\"kid\" is not a string".into()));
    }
  };
  let claims = json_object(p, "payload")?;
  let signature = b64url_decode(s.as_bytes()).ok_or_else(|| {
    TokenError::Malformed("the signature is not base64url".into())
  })?;
  Ok(Token {
    alg,
    kid,
    claims,
    signing_input: &token.as_bytes()[..h.len() + 1 + p.len()],
    signature,
  })
}

impl Token<'_> {
  /// Verifies the signature with the matching key of `keys`: the key with
  /// the token's `kid`, or without a `kid`, any key that fits the
  /// algorithm.
  pub(crate) fn verify(&self, keys: &[Jwk]) -> Result<(), TokenError> {
    let (msg, sig, alg) = (self.signing_input, &self.signature[..], self.alg);
    match &self.kid {
      Some(kid) => {
        let named: Vec<&Jwk> = keys
          .iter()
          .filter(|k| k.kid.as_ref() == Some(kid))
          .collect();
        if named.is_empty() {
          return Err(TokenError::UnknownKey(Some(kid.clone())));
        }
        if !named.iter().any(|k| k.fits(alg)) {
          return Err(TokenError::KeyMismatch(format!(
            "key {kid:?} cannot verify {} signatures",
            alg.name()
          )));
        }
        if named.iter().any(|k| k.verify(alg, msg, sig)) {
          Ok(())
        } else {
          Err(TokenError::BadSignature)
        }
      }
      None => {
        let fitting: Vec<&Jwk> = keys.iter().filter(|k| k.fits(alg)).collect();
        if fitting.is_empty() {
          return Err(TokenError::UnknownKey(None));
        }
        if fitting.iter().any(|k| k.verify(alg, msg, sig)) {
          Ok(())
        } else {
          Err(TokenError::BadSignature)
        }
      }
    }
  }
}

/// What a token's claims must say.
pub(crate) struct Expect<'a> {
  /// The issuer, compared exactly.
  pub issuer: &'a str,
  /// Accepted audiences; one of the token's must be among them.
  pub audiences: &'a [String],
  /// The current time, in seconds since the Unix epoch.
  pub now: f64,
  /// Allowed clock difference, in seconds.
  pub leeway: f64,
}

fn time_claim(
  c: &Map<String, Value>,
  name: &str,
) -> Result<Option<f64>, TokenError> {
  match c.get(name) {
    None => Ok(None),
    Some(v) => v.as_f64().map(Some).ok_or_else(|| {
      TokenError::Claim(format!("the \"{name}\" claim is not a number"))
    }),
  }
}

/// Checks issuer, audience and the validity times. `exp` is required.
pub(crate) fn check_claims(
  c: &Map<String, Value>,
  e: &Expect<'_>,
) -> Result<(), TokenError> {
  match c.get("iss") {
    Some(Value::String(s)) if s == e.issuer => {}
    Some(Value::String(s)) => {
      return Err(TokenError::Issuer(format!(
        "the token was issued by {s:?}, not by {:?}",
        e.issuer
      )));
    }
    _ => {
      return Err(TokenError::Claim("the token has no \"iss\" claim".into()));
    }
  }
  let ok = match c.get("aud") {
    Some(Value::String(a)) => e.audiences.iter().any(|x| x == a),
    Some(Value::Array(list)) => list.iter().any(|a| {
      a.as_str()
        .is_some_and(|a| e.audiences.iter().any(|x| x == a))
    }),
    _ => {
      return Err(TokenError::Claim("the token has no \"aud\" claim".into()));
    }
  };
  if !ok {
    return Err(TokenError::Audience);
  }
  let Some(exp) = time_claim(c, "exp")? else {
    return Err(TokenError::Claim(
      "the token has no expiry (\"exp\" claim)".into(),
    ));
  };
  if e.now >= exp + e.leeway {
    return Err(TokenError::Expired);
  }
  if let Some(nbf) = time_claim(c, "nbf")?
    && e.now + e.leeway < nbf
  {
    return Err(TokenError::NotYetValid);
  }
  if let Some(iat) = time_claim(c, "iat")?
    && iat > e.now + e.leeway
  {
    return Err(TokenError::IssuedInFuture);
  }
  Ok(())
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::auth::testkit::{self, SigAlg, Signer};
  use serde_json::json;

  fn alg_of(s: &Signer) -> Alg {
    Alg::parse(s.alg.name()).unwrap()
  }

  #[test]
  fn base64url_round_trips_and_is_strict() {
    for len in 0..40 {
      let b: Vec<u8> = (0..len).map(|i| (i * 37 + 11) as u8).collect();
      let s = b64url_encode(&b);
      assert!(!s.contains('='), "{s}");
      assert_eq!(b64url_decode(s.as_bytes()).as_deref(), Some(&b[..]));
      assert_eq!(s, testkit::b64(&b));
    }
    assert_eq!(b64url_encode(b"\xfb\xff"), "-_8");
    assert_eq!(
      b64url_decode(b"eyJhbGciOiJSUzI1NiJ9").unwrap(),
      br#"{"alg":"RS256"}"#
    );
    // Padding, the standard alphabet, a lone sixth bit, unused bits set,
    // a space.
    for bad in [&b"YQ=="[..], b"a+b/", b"A", b"YR", b"YWJ", b"Y Q"] {
      assert_eq!(b64url_decode(bad), None, "{bad:?}");
    }
    assert_eq!(b64url_decode(b"YQ").unwrap(), b"a");
    assert_eq!(b64url_decode(b"YWI").unwrap(), b"ab");
  }

  fn rfc_jwks(name: &str) -> Vec<Jwk> {
    let mut k = testkit::vectors()[name].clone();
    k.as_object_mut().unwrap().remove("d");
    parse_jwks(json!({ "keys": [k] }).to_string().as_bytes())
      .unwrap()
      .0
  }

  /// RFC 7515 appendix A.2: the published RS256 example verifies with its
  /// published key, and fails with its payload changed.
  #[test]
  fn rfc7515_rs256_example_verifies() {
    let keys = rfc_jwks("rsa_rfc7515");
    let v = testkit::vectors();
    let jws = v["rs256_rfc7515"].as_str().unwrap();
    let t = decode(jws).unwrap();
    assert_eq!(t.alg, Alg::Rs256);
    assert_eq!(t.claims["iss"], "joe");
    t.verify(&keys).unwrap();
    // The 10th payload character is an "i"; an "A" keeps it base64url.
    let mut forged = jws.to_string();
    assert_eq!(&forged[30..31], "i");
    forged.replace_range(30..31, "A");
    let ok = decode(&forged).is_ok_and(|t| t.verify(&keys).is_ok());
    assert!(!ok, "a changed payload must not verify");
  }

  /// RFC 7515 appendix A.3: the ES256 example.
  #[test]
  fn rfc7515_es256_example_verifies() {
    let keys = rfc_jwks("ec_rfc7515");
    let v = testkit::vectors();
    let t = decode(v["es256_rfc7515"].as_str().unwrap()).unwrap();
    assert_eq!(t.alg, Alg::Es256);
    t.verify(&keys).unwrap();
    let mut sig = t.signature.clone();
    sig[5] ^= 1;
    let bad = Token {
      signature: sig,
      ..t
    };
    assert_eq!(bad.verify(&keys), Err(TokenError::BadSignature));
  }

  /// RFC 8037 appendix A.4: the Ed25519 example (its payload is not
  /// JSON, so only the signature layer is checked).
  #[test]
  fn rfc8037_ed25519_example_verifies() {
    let keys = rfc_jwks("ed25519_rfc8037");
    let v = testkit::vectors();
    let input = v["eddsa_rfc8037_signing_input"].as_str().unwrap();
    let sig = v["eddsa_rfc8037_signature"].as_str().unwrap();
    let sig = b64url_decode(sig.as_bytes()).unwrap();
    assert!(keys[0].verify(Alg::EdDsa, input.as_bytes(), &sig));
    assert!(!keys[0].verify(Alg::EdDsa, b"other input", &sig));
    // The key is never used for another algorithm.
    assert!(!keys[0].verify(Alg::Es256, input.as_bytes(), &sig));
  }

  /// Tokens signed with each algorithm verify with the matching public
  /// key, and with no other key presented under the same key id.
  #[test]
  fn every_algorithm_signs_and_verifies() {
    let signers = Signer::all();
    let all: Vec<Jwk> = signers.iter().map(Signer::jwk).collect();
    for s in &signers {
      let tok = s.sign(&json!({"iss": "i", "aud": "a", "exp": 1}));
      let t = decode(&tok).unwrap();
      assert_eq!(t.alg, alg_of(s), "{}", s.kid);
      t.verify(&all).unwrap_or_else(|e| panic!("{}: {e}", s.kid));
      t.verify(&[s.jwk()]).unwrap();
      for o in signers.iter().filter(|o| o.kid != s.kid) {
        let mut k = o.jwk();
        k.kid = Some(s.kid.clone());
        let r = t.verify(&[k]);
        assert!(
          matches!(
            r,
            Err(TokenError::BadSignature | TokenError::KeyMismatch(_))
          ),
          "{} verified with {}'s key: {r:?}",
          s.kid,
          o.kid
        );
      }
    }
  }

  /// Algorithm confusion: HMAC keyed with a public key, an unsigned token,
  /// an ES256 token naming an RSA key, and an RSA key restricted to
  /// another RSA algorithm are all refused.
  #[test]
  fn algorithm_is_tied_to_the_key_type() {
    let rsa = Signer::rsa(SigAlg::Rs256, "rs");
    let keys = vec![rsa.jwk()];
    let n = testkit::unb64(rsa.public_jwk()["n"].as_str().unwrap());
    let hs = testkit::hs256("rs", &n, &json!({"exp": 1}));
    let e = decode(&hs).unwrap_err();
    assert!(matches!(e, TokenError::Alg(_)), "{e}");
    assert!(e.to_string().contains("shared secret"), "{e}");
    let none = testkit::unsigned("rs", &json!({"exp": 1}));
    let e = decode(&none).unwrap_err();
    assert!(e.to_string().contains("not signed"), "{e}");
    let es = Signer::es256("es");
    let tok = es.sign_with_kid(&json!({"exp": 1}), "rs");
    let t = decode(&tok).unwrap();
    assert!(matches!(t.verify(&keys), Err(TokenError::KeyMismatch(_))));
    // An RSA key restricted to RS256 does not verify PS256 ...
    let ps = Signer::rsa_with(SigAlg::Ps256, "rs", "rsa_rfc7515");
    let tok = ps.sign(&json!({"exp": 1}));
    let t = decode(&tok).unwrap();
    let mut restricted = rsa.jwk();
    restricted.alg = Some(Alg::Rs256);
    assert!(matches!(
      t.verify(&[restricted]),
      Err(TokenError::KeyMismatch(_))
    ));
    // ... unrestricted, the same key does.
    t.verify(&keys).unwrap();
  }

  #[test]
  fn unknown_key_ids_and_missing_keys() {
    let rsa = Signer::rsa(SigAlg::Rs256, "rs");
    let ed = Signer::eddsa("ed");
    let tok = rsa.sign_with_kid(&json!({"exp": 1}), "rotated");
    let t = decode(&tok).unwrap();
    assert_eq!(
      t.verify(&[rsa.jwk()]),
      Err(TokenError::UnknownKey(Some("rotated".into())))
    );
    // Without a kid, every fitting key is tried.
    let tok = rsa.sign_without_kid(&json!({"exp": 1}));
    let t = decode(&tok).unwrap();
    t.verify(&[ed.jwk(), rsa.jwk()]).unwrap();
    assert_eq!(t.verify(&[ed.jwk()]), Err(TokenError::UnknownKey(None)));
    let other = Signer::rsa(SigAlg::Ps256, "ps");
    let tok = other.sign_without_kid(&json!({"exp": 1}));
    let t = decode(&tok).unwrap();
    assert_eq!(t.verify(&[rsa.jwk()]), Err(TokenError::BadSignature));
  }

  #[test]
  fn malformed_tokens_are_errors() {
    let good = Signer::eddsa("ed").sign(&json!({"exp": 1}));
    let (h, rest) = good.split_once('.').unwrap();
    let (p, _) = rest.split_once('.').unwrap();
    let enc = |v: &[u8]| b64url_encode(v);
    let cases = [
      String::new(),
      "a".into(),
      "a.b".into(),
      "a.b.c.d".into(),
      "a.b.c.d.e".into(),
      "..".into(),
      format!("{good}.x"),
      format!("!{good}"),
      format!("{good}="),
      format!("{}.{rest}", enc(b"[1]")),
      format!("{}.{rest}", enc(b"{}")),
      format!("{}.{rest}", enc(br#"{"alg": 5}"#)),
      format!("{}.{rest}", enc(br#"{"alg":"EdDSA","kid":1}"#)),
      format!("{}.{rest}", enc(br#"{"alg":"EdDSA","crit":["exp"]}"#)),
      format!("{}.{rest}", enc(br#"{"alg":"RS512"}"#)),
      format!("{h}.{}.c2ln", enc(b"\"just a string\"")),
      format!("{h}.{}.c2ln", enc(b"{not json")),
      format!("{h}.{p}.!!"),
      "x".repeat(MAX_TOKEN_LEN + 1),
    ];
    for c in &cases {
      assert!(decode(c).is_err(), "accepted {c:?}");
    }
    assert!(decode("a.b.c.d.e").unwrap_err().to_string().contains("JWE"));
    decode(&good).unwrap();
  }

  #[test]
  fn jwk_sets_skip_unusable_keys() {
    let ed = "11qYAYKxCrfVS_7TyWQHOg7hcvPapiMlrwIaaPcHURo";
    let (keys, notes) = parse_jwks(
      json!({"keys": [
        {"kty": "oct", "k": "c2VjcmV0"},
        {"kty": "RSA", "use": "enc", "n": "AQAB", "e": "AQAB"},
        {"kty": "EC", "crv": "P-384", "x": "AA", "y": "AA"},
        {"kty": "RSA", "alg": "RS512", "n": "AQAB", "e": "AQAB"},
        {"kty": "RSA", "key_ops": ["encrypt"], "n": "AQAB", "e": "AQAB"},
        {"kty": "EC", "crv": "P-256", "x": "AA", "y": "AA"},
        {"kty": "RSA", "n": "!!", "e": "AQAB"},
        {"kty": "RSA", "alg": "ES256", "n": "AQAB", "e": "AQAB"},
        {"kty": "OKP", "crv": "Ed25519", "x": ed, "kid": "ed"},
        "not an object",
      ]})
      .to_string()
      .as_bytes(),
    )
    .unwrap();
    assert_eq!(keys.len(), 1);
    assert_eq!(keys[0].kid.as_deref(), Some("ed"));
    assert_eq!(notes.len(), 4, "{notes:?}");
    for bad in [&b"[]"[..], b"{}", b"{\"keys\": []}", b"nope"] {
      assert!(parse_jwks(bad).is_err());
    }
  }

  fn expect(now: f64) -> Expect<'static> {
    static AUD: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    Expect {
      issuer: "https://idp.example/",
      audiences: AUD.get_or_init(|| vec!["muninn".into(), "other".into()]),
      now,
      leeway: 60.0,
    }
  }

  fn claims(v: Value) -> Map<String, Value> {
    match v {
      Value::Object(m) => m,
      _ => unreachable!(),
    }
  }

  #[test]
  fn issuer_must_match_exactly() {
    let e = expect(1000.0);
    let iss = "https://idp.example/";
    let ok = json!({"iss": iss, "aud": "muninn", "exp": 2000});
    check_claims(&claims(ok), &e).unwrap();
    for iss in ["https://idp.example", "https://IDP.example/", "x", ""] {
      let c = json!({"iss": iss, "aud": "muninn", "exp": 2000});
      let r = check_claims(&claims(c), &e);
      assert!(matches!(r, Err(TokenError::Issuer(_))), "{iss}: {r:?}");
    }
    for c in [
      json!({"iss": 5, "aud": "muninn", "exp": 2000}),
      json!({"aud": "muninn", "exp": 2000}),
    ] {
      let r = check_claims(&claims(c), &e);
      assert!(matches!(r, Err(TokenError::Claim(_))), "{r:?}");
    }
  }

  #[test]
  fn audience_string_or_array() {
    let e = expect(1000.0);
    let iss = "https://idp.example/";
    for aud in [json!("muninn"), json!(["x", "other"]), json!(["muninn"])] {
      let c = json!({"iss": iss, "aud": aud, "exp": 2000});
      check_claims(&claims(c), &e).unwrap();
    }
    for aud in [json!("Muninn"), json!(["x"]), json!([]), json!([1])] {
      let c = json!({"iss": iss, "aud": aud, "exp": 2000});
      assert_eq!(check_claims(&claims(c), &e), Err(TokenError::Audience));
    }
    let c = json!({"iss": iss, "exp": 2000});
    let r = check_claims(&claims(c), &e);
    assert!(matches!(r, Err(TokenError::Claim(_))), "{r:?}");
  }

  #[test]
  fn validity_times_with_leeway() {
    let at = |now: f64, extra: Value| {
      let mut c =
        claims(json!({"iss": "https://idp.example/", "aud": "muninn"}));
      c.extend(claims(extra));
      check_claims(&c, &expect(now))
    };
    // exp: valid until exp + leeway (exclusive).
    assert_eq!(at(1059.0, json!({"exp": 1000})), Ok(()));
    assert_eq!(at(1060.0, json!({"exp": 1000})), Err(TokenError::Expired));
    assert_eq!(at(5000.0, json!({"exp": 1000.5})), Err(TokenError::Expired));
    assert!(matches!(at(0.0, json!({})), Err(TokenError::Claim(_))));
    let r = at(0.0, json!({"exp": "2000"}));
    assert!(matches!(r, Err(TokenError::Claim(_))), "{r:?}");
    // nbf: valid from nbf - leeway.
    assert_eq!(at(940.0, json!({"exp": 2000, "nbf": 1000})), Ok(()));
    assert_eq!(
      at(939.0, json!({"exp": 2000, "nbf": 1000})),
      Err(TokenError::NotYetValid)
    );
    // iat: at most leeway in the future.
    assert_eq!(at(940.0, json!({"exp": 2000, "iat": 1000})), Ok(()));
    assert_eq!(
      at(939.0, json!({"exp": 2000, "iat": 1000})),
      Err(TokenError::IssuedInFuture)
    );
    let r = at(0.0, json!({"exp": 2000, "nbf": null}));
    assert!(matches!(r, Err(TokenError::Claim(_))), "{r:?}");
  }
}
