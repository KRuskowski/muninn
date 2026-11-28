//! Paths as people write them.
//!
//! On Windows `std::fs::canonicalize` returns verbatim paths
//! (`\\?\D:\data`). They work, but they are not what users write, so
//! paths reported to them and paths compared with theirs are first
//! simplified the way the `dunce` crate does it: a verbatim drive path
//! loses its `\\?\` prefix when the plain form means the same file (no
//! reserved device names, no trailing dots or spaces, no characters the
//! plain form forbids, under the classic 260-character limit). Verbatim
//! UNC paths and anything else are kept as they are. The functions work
//! on strings, so they behave (and are tested) the same on every
//! platform; on Unix no path starts with `\\?\` in practice.

use std::path::{Path, PathBuf};

const VERBATIM: &str = r"\\?\";

/// Longest plain path Windows accepts without the verbatim prefix.
const MAX_PATH: usize = 260;

/// The plain form of a verbatim drive path (`\\?\C:\x` → `C:\x`), or
/// `None` if `s` is not one or the plain form would mean something else.
fn simplify_verbatim(s: &str) -> Option<&str> {
  let rest = s.strip_prefix(VERBATIM)?;
  let b = rest.as_bytes();
  if b.len() < 3 || !b[0].is_ascii_alphabetic() || b[1] != b':' || b[2] != b'\\'
  {
    return None;
  }
  if rest.len() >= MAX_PATH {
    return None;
  }
  let reserved = |c: &str| {
    let stem = c.split('.').next().unwrap_or("").trim_end();
    let up = stem.to_ascii_uppercase();
    matches!(
      up.as_str(),
      "CON" | "PRN" | "AUX" | "NUL" | "CONIN$" | "CONOUT$"
    ) || ((up.starts_with("COM") || up.starts_with("LPT"))
      && up.len() == 4
      && up.as_bytes()[3].is_ascii_digit())
  };
  for c in rest[3..].split('\\') {
    if c.is_empty() {
      // A trailing separator is fine; an empty component in the middle
      // is not something the plain form keeps.
      continue;
    }
    if c == "."
      || c == ".."
      || c.ends_with('.')
      || c.ends_with(' ')
      || c.chars().any(|ch| {
        matches!(ch, '/' | '<' | '>' | ':' | '"' | '|' | '?' | '*')
          || (ch as u32) < 32
      })
      || reserved(c)
    {
      return None;
    }
  }
  Some(rest)
}

/// `p` simplified for people: a verbatim drive path without `\\?\`.
pub(crate) fn display(p: &Path) -> PathBuf {
  match p.to_str().and_then(simplify_verbatim) {
    Some(plain) => PathBuf::from(plain),
    None => p.to_path_buf(),
  }
}

/// Whether two path strings name the same location once simplified:
/// case-insensitively if `fold_case` (Windows file systems), exactly
/// otherwise.
fn same_str(a: &str, b: &str, fold_case: bool) -> bool {
  let a = simplify_verbatim(a).unwrap_or(a);
  let b = simplify_verbatim(b).unwrap_or(b);
  let trim = |s: &str| s.trim_end_matches(['\\', '/']).to_string();
  let (a, b) = (trim(a), trim(b));
  if fold_case {
    a.to_lowercase() == b.to_lowercase()
  } else {
    a == b
  }
}

/// Whether `a` and `b` (both canonical, from `std::fs::canonicalize`)
/// name the same directory, whether or not either is verbatim.
pub(crate) fn same(a: &Path, b: &Path) -> bool {
  match (a.to_str(), b.to_str()) {
    (Some(x), Some(y)) => same_str(x, y, cfg!(windows)),
    _ => a == b,
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn verbatim_drive_paths_are_simplified_when_safe() {
    let s = simplify_verbatim;
    assert_eq!(s(r"\\?\C:\data\muninn"), Some(r"C:\data\muninn"));
    assert_eq!(s(r"\\?\d:\"), Some(r"d:\"));
    assert_eq!(s(r"\\?\C:\a\b\"), Some(r"C:\a\b\"));
    // Not verbatim, or not a drive path: left alone.
    assert_eq!(s(r"C:\data"), None);
    assert_eq!(s("/srv/muninn"), None);
    assert_eq!(s(r"\\?\UNC\server\share\x"), None);
    assert_eq!(s(r"\\?\Volume{0b1c}\x"), None);
    assert_eq!(s(r"\\?\C:"), None);
    // The plain form would mean something else, or is not allowed.
    for bad in [
      r"\\?\C:\data\CON",
      r"\\?\C:\nul.txt",
      r"\\?\C:\x\com1",
      r"\\?\C:\x\LPT9.log",
      r"\\?\C:\trailing.",
      r"\\?\C:\space ",
      r"\\?\C:\a\..\b",
      r"\\?\C:\a\.\b",
      r"\\?\C:\a:b",
      r"\\?\C:\a/b",
      r"\\?\C:\q?",
    ] {
      assert_eq!(s(bad), None, "{bad}");
    }
    assert_eq!(s(r"\\?\C:\x\COM10"), Some(r"C:\x\COM10"));
    assert_eq!(s(r"\\?\C:\x\console"), Some(r"C:\x\console"));
    let long = format!(r"\\?\C:\{}", "a".repeat(300));
    assert_eq!(s(&long), None);
  }

  #[test]
  fn display_strips_only_safe_prefixes() {
    assert_eq!(
      display(Path::new(r"\\?\D:\a\muninn\backups\b1")),
      PathBuf::from(r"D:\a\muninn\backups\b1")
    );
    assert_eq!(
      display(Path::new(r"\\?\UNC\host\share")),
      PathBuf::from(r"\\?\UNC\host\share")
    );
    assert_eq!(display(Path::new("/srv/x")), PathBuf::from("/srv/x"));
  }

  #[test]
  fn comparison_ignores_the_verbatim_prefix_and_case_where_asked() {
    assert!(same_str(r"\\?\D:\Data", r"D:\Data", false));
    assert!(same_str(r"\\?\D:\Data", r"d:\data\", true));
    assert!(!same_str(r"\\?\D:\Data", r"d:\data", false));
    assert!(!same_str(r"D:\data", r"D:\data2", true));
    assert!(same_str("/srv/muninn/", "/srv/muninn", false));
    assert!(!same_str("/srv/Muninn", "/srv/muninn", false));
  }
}
