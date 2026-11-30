//! Test signers for the auth module: the shared kit of the integration
//! tests, plus conversions to this crate's key type.

#[path = "../../tests/common/jose.rs"]
mod jose;

pub(crate) use jose::*;

use super::jwt::{Jwk, parse_jwks};

impl Signer {
  /// The public key, parsed as the server parses it.
  pub(crate) fn jwk(&self) -> Jwk {
    let set = serde_json::json!({ "keys": [self.public_jwk()] });
    parse_jwks(set.to_string().as_bytes()).unwrap().0.remove(0)
  }
}

/// An identity provider over HTTPS for the tests of the real fetcher.
#[path = "../../tests/common/idp.rs"]
pub(crate) mod idp;
