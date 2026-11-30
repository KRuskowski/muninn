//! Test certificates, made at test time so that no private key is ever
//! committed: a CA, and server or client certificates it signs.

use std::path::{Path, PathBuf};

use rcgen::{
  BasicConstraints, CertificateParams, DnType, ExtendedKeyUsagePurpose, IsCa,
  Issuer, KeyPair, KeyUsagePurpose,
};

/// A certificate authority.
pub struct Ca {
  issuer: Issuer<'static, KeyPair>,
  /// Its certificate, PEM.
  pub pem: String,
}

impl Ca {
  /// A new CA called `name`.
  pub fn new(name: &str) -> Ca {
    let mut params = CertificateParams::new(Vec::<String>::new()).unwrap();
    params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
    params.distinguished_name.push(DnType::CommonName, name);
    params.key_usages = vec![
      KeyUsagePurpose::KeyCertSign,
      KeyUsagePurpose::CrlSign,
      KeyUsagePurpose::DigitalSignature,
    ];
    let key = KeyPair::generate().unwrap();
    let cert = params.self_signed(&key).unwrap();
    Ca {
      issuer: Issuer::new(params, key),
      pem: cert.pem(),
    }
  }

  /// A server certificate for `localhost` and `127.0.0.1` with `serial`.
  pub fn server(&self, serial: u64) -> Leaf {
    self.leaf(&["localhost", "127.0.0.1"], serial, false)
  }

  /// A client certificate called `name`.
  pub fn client(&self, name: &str) -> Leaf {
    self.leaf(&[name], 1, true)
  }

  fn leaf(&self, names: &[&str], serial: u64, client: bool) -> Leaf {
    let names: Vec<String> = names.iter().map(|s| s.to_string()).collect();
    let mut params = CertificateParams::new(names).unwrap();
    params.serial_number = Some(serial.into());
    params.extended_key_usages = vec![if client {
      ExtendedKeyUsagePurpose::ClientAuth
    } else {
      ExtendedKeyUsagePurpose::ServerAuth
    }];
    let key = KeyPair::generate().unwrap();
    let cert = params.signed_by(&key, &self.issuer).unwrap();
    Leaf {
      pem: cert.pem(),
      der: cert.der().to_vec(),
      key_pem: key.serialize_pem(),
    }
  }

  /// Writes the CA certificate to `dir/name` and returns the path.
  pub fn write(&self, dir: &Path, name: &str) -> PathBuf {
    let p = dir.join(name);
    std::fs::write(&p, &self.pem).unwrap();
    p
  }
}

/// A certificate and its key.
#[derive(Clone)]
pub struct Leaf {
  /// The certificate, PEM.
  pub pem: String,
  /// The certificate, DER (what a TLS peer receives).
  pub der: Vec<u8>,
  /// The private key, PEM (PKCS#8).
  pub key_pem: String,
}

impl Leaf {
  /// Writes certificate and key to `dir/<name>.pem` and
  /// `dir/<name>.key` and returns both paths.
  pub fn write(&self, dir: &Path, name: &str) -> (PathBuf, PathBuf) {
    let c = dir.join(format!("{name}.pem"));
    let k = dir.join(format!("{name}.key"));
    std::fs::write(&c, &self.pem).unwrap();
    std::fs::write(&k, &self.key_pem).unwrap();
    (c, k)
  }
}
