//! Writes a golden directory: a small database in every current file
//! format plus what this version reads back from it. See
//! `tests/golden/mod.rs` and `docs/COMPATIBILITY.md`.
//!
//! ```text
//! cargo run -p muninn-db --example golden -- tests/data/golden/<version>
//! ```

#[path = "../tests/golden/mod.rs"]
mod golden;

fn main() {
  let Some(out) = std::env::args_os().nth(1) else {
    eprintln!("usage: golden <output directory>");
    std::process::exit(2);
  };
  let out = std::path::PathBuf::from(out);
  if let Err(e) = golden::generate(&out) {
    eprintln!("error: {e}");
    std::process::exit(1);
  }
  eprintln!("wrote {}", out.display());
}
