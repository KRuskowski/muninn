//! Signing test tokens with the example keys published in RFC 7515, 7517
//! and 8037 (`tests/data/jose.json`). Shared by the integration tests and
//! the crate's own unit tests (`src/auth/testkit.rs`).
#![allow(dead_code)]

use ring::rand::SystemRandom;
use ring::signature::{self, EcdsaKeyPair, Ed25519KeyPair};
use serde_json::{Value, json};

/// The vectors file.
pub const VECTORS: &str = include_str!("../data/jose.json");

/// The vectors, parsed.
pub fn vectors() -> Value {
  serde_json::from_str(VECTORS).unwrap()
}

const B64: &[u8; 64] =
  b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";

/// Unpadded base64url.
pub fn b64(b: &[u8]) -> String {
  let mut out = String::new();
  for chunk in b.chunks(3) {
    let byte = |i: usize| u32::from(chunk.get(i).copied().unwrap_or(0));
    let n = byte(0) << 16 | byte(1) << 8 | byte(2);
    for i in 0..=chunk.len() {
      out.push(B64[(n >> (18 - 6 * i)) as usize & 63] as char);
    }
  }
  out
}

/// Decodes unpadded base64url (test input only: panics on bad input).
pub fn unb64(s: &str) -> Vec<u8> {
  let mut out = Vec::new();
  let (mut acc, mut bits) = (0u32, 0u32);
  for c in s.bytes() {
    let v = B64.iter().position(|&x| x == c).expect("base64url") as u32;
    acc = (acc << 6) | v;
    bits += 6;
    if bits >= 8 {
      bits -= 8;
      out.push((acc >> bits) as u8);
      acc &= (1 << bits) - 1;
    }
  }
  out
}

/// A signature algorithm of the test signers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SigAlg {
  Rs256,
  Ps256,
  Es256,
  EdDsa,
}

impl SigAlg {
  pub fn name(self) -> &'static str {
    match self {
      SigAlg::Rs256 => "RS256",
      SigAlg::Ps256 => "PS256",
      SigAlg::Es256 => "ES256",
      SigAlg::EdDsa => "EdDSA",
    }
  }
}

enum Key {
  Rsa(ring::rsa::KeyPair),
  Ec(EcdsaKeyPair),
  Ed(Ed25519KeyPair),
}

/// Signs tokens with one key and algorithm.
pub struct Signer {
  pub alg: SigAlg,
  pub kid: String,
  key: Key,
  /// The public JWK (with `kid`, without `alg`).
  public: Value,
}

fn member(k: &Value, name: &str) -> Vec<u8> {
  unb64(k[name].as_str().unwrap())
}

fn rsa_key(k: &Value) -> ring::rsa::KeyPair {
  let c = ring::rsa::KeyPairComponents {
    public_key: ring::rsa::PublicKeyComponents {
      n: member(k, "n"),
      e: member(k, "e"),
    },
    d: member(k, "d"),
    p: member(k, "p"),
    q: member(k, "q"),
    dP: member(k, "dp"),
    dQ: member(k, "dq"),
    qInv: member(k, "qi"),
  };
  ring::rsa::KeyPair::from_components(&c).unwrap()
}

fn public_of(k: &Value, kid: &str) -> Value {
  let mut p = k.clone();
  let o = p.as_object_mut().unwrap();
  for private in ["d", "p", "q", "dp", "dq", "qi"] {
    o.remove(private);
  }
  o.insert("kid".into(), json!(kid));
  p
}

impl Signer {
  /// RS256 with the RSA key of RFC 7515 A.2, or PS256 with that of RFC
  /// 7517 A.2 (two keys, so that one never verifies the other's tokens).
  pub fn rsa(alg: SigAlg, kid: &str) -> Signer {
    let name = match alg {
      SigAlg::Rs256 => "rsa_rfc7515",
      SigAlg::Ps256 => "rsa_rfc7517",
      _ => panic!("not an RSA algorithm"),
    };
    Self::rsa_with(alg, kid, name)
  }

  /// `alg` (RS256 or PS256) with the RSA key `name` of the vectors.
  pub fn rsa_with(alg: SigAlg, kid: &str, name: &str) -> Signer {
    let v = vectors();
    let k = &v[name];
    Signer {
      alg,
      kid: kid.into(),
      key: Key::Rsa(rsa_key(k)),
      public: public_of(k, kid),
    }
  }

  /// ES256 with the P-256 key of RFC 7515 A.3.
  pub fn es256(kid: &str) -> Signer {
    let v = vectors();
    let k = &v["ec_rfc7515"];
    let mut point = vec![4u8];
    point.extend(member(k, "x"));
    point.extend(member(k, "y"));
    let pair = EcdsaKeyPair::from_private_key_and_public_key(
      &signature::ECDSA_P256_SHA256_FIXED_SIGNING,
      &member(k, "d"),
      &point,
      &SystemRandom::new(),
    )
    .unwrap();
    Signer {
      alg: SigAlg::Es256,
      kid: kid.into(),
      key: Key::Ec(pair),
      public: public_of(k, kid),
    }
  }

  /// EdDSA with the Ed25519 key of RFC 8037 A.1.
  pub fn eddsa(kid: &str) -> Signer {
    let v = vectors();
    let k = &v["ed25519_rfc8037"];
    let pair = Ed25519KeyPair::from_seed_and_public_key(
      &member(k, "d"),
      &member(k, "x"),
    )
    .unwrap();
    Signer {
      alg: SigAlg::EdDsa,
      kid: kid.into(),
      key: Key::Ed(pair),
      public: public_of(k, kid),
    }
  }

  /// One signer per algorithm, with key ids `rs`, `ps`, `es` and `ed`.
  pub fn all() -> Vec<Signer> {
    vec![
      Signer::rsa(SigAlg::Rs256, "rs"),
      Signer::rsa(SigAlg::Ps256, "ps"),
      Signer::es256("es"),
      Signer::eddsa("ed"),
    ]
  }

  /// The public key as a JWK (with this signer's `kid`).
  pub fn public_jwk(&self) -> Value {
    self.public.clone()
  }

  /// The raw signature of `msg`.
  pub fn raw_sign(&self, msg: &[u8]) -> Vec<u8> {
    let rng = SystemRandom::new();
    match &self.key {
      Key::Rsa(k) => {
        let pad: &'static dyn signature::RsaEncoding = match self.alg {
          SigAlg::Rs256 => &signature::RSA_PKCS1_SHA256,
          _ => &signature::RSA_PSS_SHA256,
        };
        let mut sig = vec![0; k.public().modulus_len()];
        k.sign(pad, &rng, msg, &mut sig).unwrap();
        sig
      }
      Key::Ec(k) => k.sign(&rng, msg).unwrap().as_ref().to_vec(),
      Key::Ed(k) => k.sign(msg).as_ref().to_vec(),
    }
  }

  /// A token with header `header` (taken as is) and payload `claims`.
  pub fn sign_header(&self, header: &Value, claims: &Value) -> String {
    let input = format!(
      "{}.{}",
      b64(header.to_string().as_bytes()),
      b64(claims.to_string().as_bytes())
    );
    let sig = self.raw_sign(input.as_bytes());
    format!("{input}.{}", b64(&sig))
  }

  /// A token naming this signer's algorithm and key id.
  pub fn sign(&self, claims: &Value) -> String {
    self.sign_header(&json!({"alg": self.alg.name(), "kid": self.kid}), claims)
  }

  /// A token naming key id `kid` instead of this signer's.
  pub fn sign_with_kid(&self, claims: &Value, kid: &str) -> String {
    self.sign_header(&json!({"alg": self.alg.name(), "kid": kid}), claims)
  }

  /// A token without a key id.
  pub fn sign_without_kid(&self, claims: &Value) -> String {
    self.sign_header(&json!({"alg": self.alg.name()}), claims)
  }
}

/// A JWK set of the signers' public keys.
pub fn jwks(signers: &[&Signer]) -> String {
  let keys: Vec<Value> = signers.iter().map(|s| s.public_jwk()).collect();
  json!({ "keys": keys }).to_string()
}

/// An unsigned token (`alg: none`) naming key `kid`.
pub fn unsigned(kid: &str, claims: &Value) -> String {
  format!(
    "{}.{}.",
    b64(json!({"alg": "none", "kid": kid}).to_string().as_bytes()),
    b64(claims.to_string().as_bytes())
  )
}

/// An HS256 token keyed with `secret` (for example a public key's bytes,
/// the classic algorithm-confusion forgery).
pub fn hs256(kid: &str, secret: &[u8], claims: &Value) -> String {
  let input = format!(
    "{}.{}",
    b64(json!({"alg": "HS256", "kid": kid}).to_string().as_bytes()),
    b64(claims.to_string().as_bytes())
  );
  let key = ring::hmac::Key::new(ring::hmac::HMAC_SHA256, secret);
  let tag = ring::hmac::sign(&key, input.as_bytes());
  format!("{input}.{}", b64(tag.as_ref()))
}
