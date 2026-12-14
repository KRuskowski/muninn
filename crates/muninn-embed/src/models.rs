//! The models muninn knows by name: where to download them and how to
//! use them.

use crate::{ModelSettings, Pooling};

/// One file of a known model, as published.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ModelFile {
  /// File name inside the model directory.
  pub name: &'static str,
  /// SHA-256 of the file, lowercase hex.
  pub sha256: &'static str,
  /// Size in bytes.
  pub size: u64,
}

/// A model muninn knows by name: `muninn model fetch <name>` downloads
/// it, and a schema may name it without further settings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct KnownModel {
  /// The name used in schemas and on the command line, also the name of
  /// its directory under the models directory.
  pub name: &'static str,
  /// What it is good for, in a sentence.
  pub description: &'static str,
  /// The Hugging Face repository it comes from.
  pub repo: &'static str,
  /// The repository revision (commit) the files are taken from.
  pub revision: &'static str,
  /// The licence of the weights (SPDX).
  pub license: &'static str,
  /// The files muninn uses, with their hashes.
  pub files: &'static [ModelFile],
  /// Dimensions of its vectors.
  pub dim: usize,
  /// How token vectors are pooled.
  pub pooling: Pooling,
  /// Whether vectors are normalised to length 1.
  pub normalize: bool,
  /// Tokens per text (longer texts are cut).
  pub max_tokens: usize,
  /// Put in front of a search query before embedding it.
  pub query_prefix: &'static str,
  /// Put in front of a document's text before embedding it.
  pub document_prefix: &'static str,
}

impl KnownModel {
  /// The download address of `file`, at the pinned revision.
  pub fn url(&self, file: &ModelFile) -> String {
    format!(
      "https://huggingface.co/{}/resolve/{}/{}",
      self.repo, self.revision, file.name
    )
  }

  /// The model file holding the weights.
  pub fn weights(&self) -> &'static ModelFile {
    self
      .files
      .iter()
      .find(|f| f.name == crate::WEIGHTS_FILE)
      .unwrap_or(&self.files[0])
  }

  /// Total size of its files in bytes.
  pub fn size(&self) -> u64 {
    self.files.iter().map(|f| f.size).sum()
  }

  /// How to run it.
  pub fn settings(&self) -> ModelSettings {
    ModelSettings {
      pooling: self.pooling,
      normalize: self.normalize,
      max_tokens: self.max_tokens,
      query_prefix: self.query_prefix.to_string(),
      document_prefix: self.document_prefix.to_string(),
    }
  }
}

const BGE_QUERY: &str =
  "Represent this sentence for searching relevant passages: ";

/// The tokenizer the two BGE English models share.
const BGE_TOKENIZER: ModelFile = ModelFile {
  name: "tokenizer.json",
  sha256: "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
  size: 711_396,
};

static KNOWN: [KnownModel; 3] = [
  KnownModel {
    name: "bge-small-en-v1.5",
    description: "BAAI's small English retrieval model: 384 dimensions, \
      fast, good quality for its size",
    repo: "BAAI/bge-small-en-v1.5",
    revision: "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
    license: "MIT",
    files: &[
      ModelFile {
        name: "config.json",
        sha256: "094f8e891b932f2000c92cfc663bac4c62069f5d8af5b5278c4306aef3084750",
        size: 743,
      },
      BGE_TOKENIZER,
      ModelFile {
        name: "model.safetensors",
        sha256: "3c9f31665447c8911517620762200d2245a2518d6e7208acc78cd9db317e21ad",
        size: 133_466_304,
      },
    ],
    dim: 384,
    pooling: Pooling::Cls,
    normalize: true,
    max_tokens: 512,
    query_prefix: BGE_QUERY,
    document_prefix: "",
  },
  KnownModel {
    name: "bge-base-en-v1.5",
    description: "BAAI's base English retrieval model: 768 dimensions, \
      better quality, about three times slower than bge-small",
    repo: "BAAI/bge-base-en-v1.5",
    revision: "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a",
    license: "MIT",
    files: &[
      ModelFile {
        name: "config.json",
        sha256: "bc00af31a4a31b74040d73370aa83b62da34c90b75eb77bfa7db039d90abd591",
        size: 777,
      },
      BGE_TOKENIZER,
      ModelFile {
        name: "model.safetensors",
        sha256: "c7c1988aae201f80cf91a5dbbd5866409503b89dcaba877ca6dba7dd0a5167d7",
        size: 437_955_512,
      },
    ],
    dim: 768,
    pooling: Pooling::Cls,
    normalize: true,
    max_tokens: 512,
    query_prefix: BGE_QUERY,
    document_prefix: "",
  },
  KnownModel {
    name: "all-MiniLM-L6-v2",
    description: "sentence-transformers' small general-purpose English \
      model: 384 dimensions, 6 layers (the fastest here), texts up to 256 \
      tokens",
    repo: "sentence-transformers/all-MiniLM-L6-v2",
    revision: "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
    license: "Apache-2.0",
    files: &[
      ModelFile {
        name: "config.json",
        sha256: "953f9c0d463486b10a6871cc2fd59f223b2c70184f49815e7efbcab5d8908b41",
        size: 612,
      },
      ModelFile {
        name: "tokenizer.json",
        sha256: "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
        size: 466_247,
      },
      ModelFile {
        name: "model.safetensors",
        sha256: "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db",
        size: 90_868_376,
      },
    ],
    dim: 384,
    pooling: Pooling::Mean,
    normalize: true,
    max_tokens: 256,
    query_prefix: "",
    document_prefix: "",
  },
];

/// Every model muninn knows by name.
pub fn known_models() -> &'static [KnownModel] {
  &KNOWN
}

/// The known model called `name`, if any.
pub fn known_model(name: &str) -> Option<&'static KnownModel> {
  KNOWN.iter().find(|m| m.name == name)
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn table_is_consistent() {
    for m in known_models() {
      assert_eq!(known_model(m.name), Some(m));
      let mut names: Vec<_> = m.files.iter().map(|f| f.name).collect();
      names.sort_unstable();
      assert_eq!(names, crate::MODEL_FILES, "{}", m.name);
      for f in m.files {
        assert_eq!(f.sha256.len(), 64);
        assert!(f.sha256.bytes().all(|b| b.is_ascii_hexdigit()));
        assert!(!f.sha256.bytes().any(|b| b.is_ascii_uppercase()));
      }
      assert_eq!(m.revision.len(), 40);
      assert!(m.url(m.weights()).ends_with("/model.safetensors"));
    }
  }
}
