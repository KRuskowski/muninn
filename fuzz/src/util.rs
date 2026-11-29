//! Helpers shared by the harnesses.

use std::path::{Path, PathBuf};

use muninn_core::container::MAGIC;
use muninn_core::crc32c::Crc32c;

/// Rewrites the CRC-32C in a container's footer to match its bytes, so a
/// mutated file gets past the checksum to the parsers behind it. Does
/// nothing to bytes that do not end like a container.
pub fn fix_crc(b: &mut [u8]) {
  let n = b.len();
  if n < 128 || b[n - 8..] != MAGIC {
    return;
  }
  let mut c = Crc32c::new();
  c.update(&b[..n - 64]);
  b[n - 52..n - 48].copy_from_slice(&c.finish().to_le_bytes());
}

/// Runs `f` again while it fails with `EINTR`, and panics on any other
/// error. The harness needs this around every system call it makes:
/// libFuzzer's timeout alarm (`SIGALRM`, installed without `SA_RESTART`)
/// interrupts them, and some, such as the `copy_file_range` behind
/// `std::fs::copy`, are not retried by the standard library.
pub fn io<T>(mut f: impl FnMut() -> std::io::Result<T>) -> T {
  loop {
    match f() {
      Ok(v) => return v,
      Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
      Err(e) => panic!("harness I/O failed: {e}"),
    }
  }
}

/// Like [`io`] for muninn calls the harness needs to succeed (setting up
/// valid data): retried while they fail with an interrupted system call.
pub fn ok<T>(mut f: impl FnMut() -> muninn::Result<T>) -> T {
  loop {
    match f() {
      Ok(v) => return v,
      Err(e) if interrupted(&e) => continue,
      Err(e) => panic!("harness setup failed: {e}"),
    }
  }
}

/// Whether a muninn error is an interrupted system call: the harness's
/// environment, not the data under test.
pub fn interrupted(e: &muninn::Error) -> bool {
  matches!(e, muninn::Error::Io(io)
    if io.kind() == std::io::ErrorKind::Interrupted)
}

/// A scratch directory private to this process (on tmpfs when there is
/// one), emptied on each call. Directories left by processes that no
/// longer run (libFuzzer's `-fork` mode restarts them often) are removed.
pub fn scratch_dir(name: &str) -> PathBuf {
  let base = if Path::new("/dev/shm").is_dir() {
    PathBuf::from("/dev/shm")
  } else {
    std::env::temp_dir()
  };
  remove_stale(&base);
  let p = base.join(format!("muninn-fuzz-{}-{name}", std::process::id()));
  let _ = std::fs::remove_dir_all(&p);
  io(|| std::fs::create_dir_all(&p));
  p
}

fn remove_stale(base: &Path) {
  if !Path::new("/proc/self").exists() {
    return;
  }
  let Ok(entries) = std::fs::read_dir(base) else {
    return;
  };
  for e in entries.flatten() {
    let name = e.file_name().to_string_lossy().into_owned();
    let Some(pid) = name
      .strip_prefix("muninn-fuzz-")
      .and_then(|r| r.split('-').next())
    else {
      continue;
    };
    if !Path::new("/proc").join(pid).exists() {
      let _ = std::fs::remove_dir_all(e.path());
    }
  }
}

/// The entries of `dir`, listed again if the listing is interrupted.
pub fn entries(dir: &Path) -> Vec<std::fs::DirEntry> {
  io(|| std::fs::read_dir(dir)?.collect())
}

/// Copies a directory tree.
pub fn copy_dir(from: &Path, to: &Path) {
  io(|| std::fs::create_dir_all(to));
  for e in entries(from) {
    let dst = to.join(e.file_name());
    if io(|| e.file_type()).is_dir() {
      copy_dir(&e.path(), &dst);
    } else {
      io(|| std::fs::copy(e.path(), &dst));
    }
  }
}

/// Every regular file under `dir`, sorted.
pub fn files_under(dir: &Path) -> Vec<PathBuf> {
  let mut out = Vec::new();
  let mut stack = vec![dir.to_path_buf()];
  while let Some(d) = stack.pop() {
    for e in entries(&d) {
      if io(|| e.file_type()).is_dir() {
        stack.push(e.path());
      } else {
        out.push(e.path());
      }
    }
  }
  out.sort();
  out
}

/// Reads little-endian integers off the front of a byte string, yielding
/// zeros once it runs out.
pub struct Bytes<'a>(pub &'a [u8]);

impl Bytes<'_> {
  pub fn u8(&mut self) -> u8 {
    match self.0.split_first() {
      Some((&b, rest)) => {
        self.0 = rest;
        b
      }
      None => 0,
    }
  }

  pub fn u16(&mut self) -> u16 {
    u16::from_le_bytes([self.u8(), self.u8()])
  }

  pub fn u32(&mut self) -> u32 {
    u32::from_le_bytes([self.u8(), self.u8(), self.u8(), self.u8()])
  }

  pub fn take(&mut self, n: usize) -> &[u8] {
    let n = n.min(self.0.len());
    let (a, b) = self.0.split_at(n);
    self.0 = b;
    a
  }

  pub fn is_empty(&self) -> bool {
    self.0.is_empty()
  }
}
