//! Keeping maps in RAM, against what the OS itself reports: `preload`
//! makes a cold file resident, `resident_bytes` sees exactly the pages
//! that were read, and a `MemoryLock` pins pages (Linux: `VmLck` in
//! /proc/self/status; Windows: the `Locked` bit of `QueryWorkingSetEx`)
//! until it is dropped.
//!
//! "Cold" on Linux: the file's pages are dropped from the page cache with
//! `posix_fadvise(POSIX_FADV_DONTNEED)` (no root needed) before it is
//! mapped. On Windows a new map starts outside the process's working set,
//! which is what `resident_bytes` measures there.

mod common;

use std::io::Write;
use std::path::Path;

use common::TestDir;
use muninn_core::Region;
#[cfg(target_os = "linux")]
use muninn_store::advise;
use muninn_store::{
  Advice, MemoryLock, locked_bytes, map_file_with, page_size, preload,
  resident_bytes,
};

/// Writes `len` bytes of varied content and syncs them, so eviction can
/// drop every page (dirty pages would stay).
fn write_file(path: &Path, len: usize) {
  let mut f = std::fs::File::create(path).unwrap();
  let data: Vec<u8> = (0..len).map(|i| (i * 7 % 251) as u8).collect();
  f.write_all(&data).unwrap();
  f.sync_all().unwrap();
}

/// Drops the file's pages from the page cache (Linux). Pages mapped into
/// a process stay, so call it before mapping.
#[cfg(target_os = "linux")]
fn evict(path: &Path) {
  use std::os::fd::AsRawFd;
  let f = std::fs::File::open(path).unwrap();
  // SAFETY: a valid open descriptor; the advice only drops clean cached
  // pages and never changes the file.
  let rc = unsafe {
    libc::posix_fadvise(f.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED)
  };
  assert_eq!(rc, 0);
}

#[cfg(not(target_os = "linux"))]
fn evict(_path: &Path) {}

/// Whether a fresh map of an evicted file starts out not resident: on
/// Linux after `evict`, on Windows always (the working set is per
/// process). Elsewhere the page cache may hold it.
const COLD_MAPS: bool = cfg!(any(target_os = "linux", windows));

fn cold_map(dir: &TestDir, name: &str, len: usize) -> Region {
  let p = dir.path().join(name);
  write_file(&p, len);
  evict(&p);
  map_file_with(&p, Advice::Random).unwrap()
}

#[test]
fn preload_reads_a_cold_file_into_ram() {
  let dir = TestDir::new("preload");
  let len = 4 << 20;
  let r = cold_map(&dir, "f", len + 123);
  if COLD_MAPS {
    let before = resident_bytes(&r).unwrap();
    assert!(
      before < r.len() as u64 / 4,
      "{before} of {} resident",
      r.len()
    );
  }
  preload(&r).unwrap();
  assert_eq!(resident_bytes(&r).unwrap(), r.len() as u64);
  // The bytes are unchanged.
  let b = r.bytes();
  assert!(
    (0..b.len())
      .step_by(4093)
      .all(|i| b[i] == (i * 7 % 251) as u8)
  );
}

/// `Advice::WillNeed` (which `preload` starts with) reads the whole range
/// ahead, without anything touching it. Linux reads only the first
/// read-ahead window (128 to 256 KiB) of each `madvise` call, so one call
/// for the whole map left the rest to be read a page at a time.
#[cfg(target_os = "linux")]
#[test]
fn will_need_reads_a_whole_cold_file_ahead() {
  let dir = TestDir::new("willneed");
  let r = cold_map(&dir, "f", 8 << 20);
  assert!(resident_bytes(&r).unwrap() < r.len() as u64 / 4);
  advise(&r, Advice::WillNeed).unwrap();
  let start = std::time::Instant::now();
  let mut got = 0;
  while start.elapsed() < std::time::Duration::from_secs(20) {
    got = resident_bytes(&r).unwrap();
    if got == r.len() as u64 {
      return;
    }
    std::thread::sleep(std::time::Duration::from_millis(20));
  }
  panic!("only {got} of {} bytes were read ahead", r.len());
}

#[test]
fn resident_bytes_counts_the_pages_that_were_read() {
  let dir = TestDir::new("resident");
  let p = page_size();
  let pages = 4096;
  let r = cold_map(&dir, "f", pages * p);
  let page = |i: usize| r.slice(i * p..(i + 1) * p).unwrap();
  let touched = [0, 1, 7, 100];
  for &i in &touched {
    std::hint::black_box(r.bytes()[i * p + 5]);
  }
  for &i in &touched {
    assert_eq!(resident_bytes(&page(i)).unwrap(), p as u64, "page {i}");
  }
  // Part of a resident page counts only with its own bytes.
  let part = r.slice(7 * p + 10..7 * p + 30).unwrap();
  assert_eq!(resident_bytes(&part).unwrap(), 20);
  let total = resident_bytes(&r).unwrap();
  assert!(total >= (touched.len() * p) as u64);
  if COLD_MAPS {
    // Advice::Random: no read-ahead, so far from every touched page
    // nothing was read.
    assert_eq!(resident_bytes(&page(pages / 2)).unwrap(), 0);
    assert!(total < (pages * p / 4) as u64, "{total}");
  }
}

/// Locked memory of the process according to the OS, in bytes.
#[cfg(target_os = "linux")]
fn os_locked() -> u64 {
  let s = std::fs::read_to_string("/proc/self/status").unwrap();
  let kib: u64 = s
    .lines()
    .find_map(|l| l.strip_prefix("VmLck:"))
    .and_then(|v| v.split_whitespace().next()?.parse().ok())
    .unwrap();
  kib * 1024
}

/// The working-set attributes of every page of `r` (`QueryWorkingSetEx`).
#[cfg(windows)]
fn page_attributes(r: &Region) -> Vec<usize> {
  use windows_sys::Win32::System::ProcessStatus::{
    PSAPI_WORKING_SET_EX_INFORMATION, QueryWorkingSetEx,
  };
  use windows_sys::Win32::System::Threading::GetCurrentProcess;
  let p = page_size();
  let base = r.bytes().as_ptr() as usize;
  let n = r.len().div_ceil(p);
  let mut info: Vec<PSAPI_WORKING_SET_EX_INFORMATION> = (0..n)
    .map(|i| PSAPI_WORKING_SET_EX_INFORMATION {
      VirtualAddress: (base + i * p) as *mut _,
      ..Default::default()
    })
    .collect();
  let cb = (n * std::mem::size_of::<PSAPI_WORKING_SET_EX_INFORMATION>()) as u32;
  // SAFETY: `info` holds `n` initialised entries, `cb` bytes in all.
  let ok = unsafe {
    QueryWorkingSetEx(GetCurrentProcess(), info.as_mut_ptr().cast(), cb)
  };
  assert_ne!(ok, 0);
  info
    .iter()
    // SAFETY: every bit pattern of the union is a valid usize.
    .map(|e| unsafe { e.VirtualAttributes.Flags })
    .collect()
}

/// Pages of `r` that are locked: in the working set (`Valid`, bit 0) and
/// `Locked` (bit 22). Bit 22 means `Locked` only for valid pages: for a
/// page outside the working set the attributes have the `Invalid`
/// layout, where bits 22 and 23 are its `Location` (1: on the standby
/// list), so a cached page outside the working set must not count.
#[cfg(windows)]
fn locked_pages(r: &Region) -> usize {
  page_attributes(r)
    .iter()
    .filter(|&&f| f & 1 != 0 && (f >> 22) & 1 != 0)
    .count()
}

/// For failure messages: pages in the working set, of them locked, and
/// pages outside it with bit 22 set (on the standby list).
#[cfg(windows)]
fn page_states(r: &Region) -> (usize, usize, usize) {
  let a = page_attributes(r);
  let valid = a.iter().filter(|&&f| f & 1 != 0).count();
  let bit22 = |f: usize| (f >> 22) & 1 != 0;
  let locked = a.iter().filter(|&&f| f & 1 != 0 && bit22(f)).count();
  let standby = a.iter().filter(|&&f| f & 1 == 0 && bit22(f)).count();
  (valid, locked, standby)
}

/// Locked memory is counted per process: tests that lock take turns.
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn serial() -> std::sync::MutexGuard<'static, ()> {
  SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

#[test]
fn memory_lock_pins_pages_until_dropped() {
  let _g = serial();
  let dir = TestDir::new("lock");
  let p = page_size();
  let r = cold_map(&dir, "f", 64 * p + 1);
  let span = (65 * p) as u64;
  let before = locked_bytes();
  #[cfg(target_os = "linux")]
  let os_before = os_locked();
  let lock = MemoryLock::new(&r).unwrap();
  assert_eq!(lock.bytes(), span);
  assert_eq!(locked_bytes(), before + span);
  // Locking reads every page in.
  assert_eq!(resident_bytes(&r).unwrap(), r.len() as u64);
  #[cfg(target_os = "linux")]
  assert_eq!(os_locked(), os_before + span);
  #[cfg(windows)]
  assert_eq!(locked_pages(&r), 65);
  // An empty region locks nothing.
  let empty = MemoryLock::new(&r.slice(5..5).unwrap()).unwrap();
  assert_eq!(empty.bytes(), 0);
  drop(empty);
  assert_eq!(locked_bytes(), before + span);
  drop(lock);
  assert_eq!(locked_bytes(), before);
  #[cfg(target_os = "linux")]
  assert_eq!(os_locked(), os_before);
  #[cfg(windows)]
  assert_eq!(
    locked_pages(&r),
    0,
    "(valid, locked, standby) {:?}",
    page_states(&r)
  );
}

/// A lock that fails part-way leaves nothing locked. Linux marks the
/// range locked before it reads the pages in; here reading fails because
/// the file was cut short after it was mapped (pages past the end cannot
/// be read), which is what a cgroup out of memory does too.
#[cfg(target_os = "linux")]
#[test]
fn a_failed_lock_leaves_nothing_locked() {
  let _g = serial();
  let dir = TestDir::new("lock-fail");
  let p = page_size();
  let path = dir.path().join("f");
  write_file(&path, 256 * p);
  let r = map_file_with(&path, Advice::Random).unwrap();
  // Never touched past the new end: that would be SIGBUS.
  std::fs::OpenOptions::new()
    .write(true)
    .open(&path)
    .unwrap()
    .set_len(p as u64)
    .unwrap();
  let before = locked_bytes();
  let os_before = os_locked();
  let e = MemoryLock::new(&r).unwrap_err();
  assert!(e.to_string().contains("locking 1.0 MiB"), "{e}");
  assert!(!matches!(e, muninn_core::Error::ResourceLimit(_)), "{e}");
  assert_eq!(locked_bytes(), before);
  assert_eq!(os_locked(), os_before, "pages stayed locked after {e}");
}

#[cfg(windows)]
fn working_set() -> (usize, usize) {
  use windows_sys::Win32::System::Memory::GetProcessWorkingSetSizeEx;
  use windows_sys::Win32::System::Threading::GetCurrentProcess;
  let (mut min, mut max, mut flags) = (0usize, 0usize, 0u32);
  // SAFETY: three valid out pointers; the pseudo handle needs no closing.
  let ok = unsafe {
    GetProcessWorkingSetSizeEx(
      GetCurrentProcess(),
      &mut min,
      &mut max,
      &mut flags,
    )
  };
  assert_ne!(ok, 0);
  (min, max)
}

/// Locking raises the minimum working set by the locked size, and the
/// last unlock puts both sizes back.
#[cfg(windows)]
#[test]
fn working_set_returns_to_its_size_when_the_last_lock_drops() {
  let _g = serial();
  let dir = TestDir::new("ws");
  let r = cold_map(&dir, "f", 8 << 20);
  let base = working_set();
  let a = MemoryLock::new(&r.slice(0..4 << 20).unwrap()).unwrap();
  let b = MemoryLock::new(&r.slice(4 << 20..8 << 20).unwrap()).unwrap();
  let raised = working_set();
  assert!(raised.0 >= base.0 + (8 << 20), "{base:?} -> {raised:?}");
  assert!(raised.1 >= raised.0, "{raised:?}");
  drop(a);
  assert!(working_set().0 >= base.0 + (4 << 20));
  drop(b);
  assert_eq!(working_set(), base);
}

/// Without a raised working set, Windows refuses to lock more than about
/// the default minimum working set: the error says so and nothing stays
/// locked.
#[cfg(windows)]
#[test]
fn a_lock_beyond_the_working_set_is_a_resource_limit() {
  let _g = serial();
  let dir = TestDir::new("ws-fail");
  let r = cold_map(&dir, "f", 16 << 20);
  let base = working_set();
  let before = locked_bytes();
  muninn_store::skip_working_set_raise_for_tests(true);
  let res = MemoryLock::new(&r);
  muninn_store::skip_working_set_raise_for_tests(false);
  let e = res.unwrap_err();
  let muninn_core::Error::ResourceLimit(m) = &e else {
    panic!("not a ResourceLimit error: {e:?}");
  };
  assert!(m.contains("working set"), "{m}");
  assert_eq!(locked_bytes(), before);
  let states = page_states(&r);
  assert_eq!(locked_pages(&r), 0, "(valid, locked, standby) {states:?}");
  assert_eq!(working_set(), base);
}
