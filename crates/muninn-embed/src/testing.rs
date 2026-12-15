//! The tiny test model (a BERT encoder with random weights, written by
//! `scripts/tiny-onnx-model.py`) and its reference vectors, for tests of
//! muninn and muninn-embed that must not download anything. Not part of
//! the stable API: the files live in the repository, not in the
//! published crate.

use std::path::{Path, PathBuf};

/// Dimensions of the tiny model's vectors.
pub const TINY_DIM: usize = 32;

/// The directory holding the tiny model in this repository.
pub fn tiny_model_dir() -> PathBuf {
  Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/tiny")
}

/// Copies the tiny model's three files into `dir` (created if needed),
/// as a model directory of a models directory.
pub fn write_tiny_model(dir: &Path) -> std::io::Result<()> {
  std::fs::create_dir_all(dir)?;
  for f in crate::MODEL_FILES {
    std::fs::copy(tiny_model_dir().join(f), dir.join(f))?;
  }
  Ok(())
}
