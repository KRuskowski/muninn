//! Runs the examples the user guide shows (`examples/*.rs`), twice each
//! (they must also work on an existing data directory), and checks that
//! README.md shows the quick start example exactly as it is in
//! `examples/quickstart.rs`.
//!
//! The examples write to directories relative to the working directory,
//! so the single test below runs them one after another, each in a fresh
//! directory. Their printed output is checked by `book/tests/samples.py`.

mod common;

/// Includes `examples/<name>.rs` as a module whose `run()` calls the
/// example's `main()`.
macro_rules! example {
  ($name:ident) => {
    mod $name {
      include!(concat!("../examples/", stringify!($name), ".rs"));
      pub fn run() -> muninn::Result<()> {
        main()
      }
    }
  };
}

example!(quickstart);
example!(documents);
example!(search);
example!(filters);
example!(text);
example!(tuning);
example!(durability);
example!(backup);

/// An example's name and its `main`.
type Example = (&'static str, fn() -> muninn::Result<()>);

#[test]
fn guide_examples_run() {
  let examples: [Example; 8] = [
    ("quickstart", quickstart::run),
    ("documents", documents::run),
    ("search", search::run),
    ("filters", filters::run),
    ("text", text::run),
    ("tuning", tuning::run),
    ("durability", durability::run),
    ("backup", backup::run),
  ];
  let root = common::TestDir::new("guide-examples");
  let before = std::env::current_dir().unwrap();
  for (name, run) in examples {
    let dir = root.path().join(name);
    std::fs::create_dir_all(&dir).unwrap();
    std::env::set_current_dir(&dir).unwrap();
    for round in 1..=2 {
      if let Err(e) = run() {
        // Leave the directory before `root` is removed (Windows cannot
        // remove the working directory).
        std::env::set_current_dir(&before).unwrap();
        panic!("example {name} failed in run {round}: {e}");
      }
    }
  }
  std::env::set_current_dir(&before).unwrap();
}

/// The code of `examples/quickstart.rs` between its `ANCHOR: all` and
/// `ANCHOR_END: all` lines, without any other anchor lines.
fn quickstart_code() -> String {
  let src = include_str!("../examples/quickstart.rs").replace('\r', "");
  let start = src.find("// ANCHOR: all\n").expect("ANCHOR: all");
  let end = src.find("// ANCHOR_END: all").expect("ANCHOR_END: all");
  src[start..end]
    .lines()
    .filter(|l| !l.trim_start().starts_with("// ANCHOR"))
    .map(|l| format!("{l}\n"))
    .collect()
}

#[test]
fn readme_shows_the_quickstart_example() {
  let readme = include_str!("../../../README.md").replace('\r', "");
  let block = readme
    .split("```rust\n")
    .nth(1)
    .and_then(|rest| rest.split("```\n").next())
    .expect("README.md has a ```rust block");
  assert_eq!(
    block,
    quickstart_code(),
    "README.md's Rust example must be crates/muninn/examples/quickstart.rs \
     between its ANCHOR: all lines; copy it over"
  );
}

/// The crate's own README (shown on crates.io) carries the same example.
#[test]
fn crate_readme_shows_the_quickstart_example() {
  let readme = include_str!("../README.md").replace('\r', "");
  let block = readme
    .split("```rust\n")
    .nth(1)
    .and_then(|rest| rest.split("```\n").next())
    .expect("crates/muninn/README.md has a ```rust block");
  assert_eq!(
    block,
    quickstart_code(),
    "crates/muninn/README.md's Rust example must be \
     crates/muninn/examples/quickstart.rs between its ANCHOR: all lines; \
     copy it over"
  );
}
