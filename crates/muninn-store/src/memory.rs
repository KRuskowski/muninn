//! Keeping memory-mapped files in RAM: preloading, locking, and measuring
//! how much of a map is resident.
//!
//! A mapped file is read lazily: a page is read from disk the first time
//! it is touched, and the OS may drop it again under memory pressure.
//! That is cheap to open but makes the first accesses (and accesses after
//! eviction) as slow as the disk. These functions control it per
//! [`Region`]:
//!
//! - [`preload`] reads every page of a region now and maps it into the
//!   process: `madvise(MADV_WILLNEED)` (Unix) or `PrefetchVirtualMemory`
//!   (Windows) starts the reads, then one byte of every page is read.
//!   The pages may still be evicted later.
//! - [`MemoryLock`] pins the pages of a region in RAM until it is dropped:
//!   `mlock` on Unix; on Windows `VirtualLock`, after raising the
//!   process's minimum working set by the locked size (Windows lets a
//!   process lock only about its minimum working set). Locking reads
//!   every page that is not resident yet. Locks do not nest: as with
//!   `mlock`, unlocking a page unlocks it for every lock that covers it,
//!   so lock each map once (muninn locks whole-file maps, which never
//!   share pages).
//! - [`resident_bytes`] counts the bytes of a region in RAM right now:
//!   `mincore` on Unix (the page cache), `QueryWorkingSetEx` on Windows
//!   (the process's working set).
//!
//! When a lock fails because a limit is too small (`RLIMIT_MEMLOCK` on
//! Unix, the working-set quota on Windows), the error is
//! [`Error::ResourceLimit`] and its message says how much was asked, the
//! limit, and how to raise it.
//!
//! None of this changes the bytes of a region or what is on disk.

use std::sync::atomic::{AtomicU64, Ordering};

use muninn_core::{Error, Region, Result};

/// Bytes locked by every live [`MemoryLock`] in this process. Changed
/// only by the platform's `lock` and `unlock`, together with the lock
/// itself (on Windows under the working-set mutex, so the working set
/// always matches it).
static LOCKED: AtomicU64 = AtomicU64::new(0);

/// Size of a virtual memory page in bytes.
pub fn page_size() -> usize {
  imp::page_size()
}

/// The pages holding `bytes`: their start address and total length.
fn span(bytes: &[u8]) -> (usize, usize) {
  let page = page_size();
  let start = bytes.as_ptr() as usize;
  let aligned = start & !(page - 1);
  let end = (start + bytes.len()).next_multiple_of(page);
  (aligned, end - aligned)
}

/// Reads one byte of every page of `bytes`, so each page is read from
/// disk (if needed) and mapped into the process.
fn touch(bytes: &[u8]) {
  let page = page_size();
  let first = (page - bytes.as_ptr() as usize % page) % page;
  let mut i = 0;
  while i < bytes.len() {
    // SAFETY: `i < bytes.len()`, so the pointer comes from a live shared
    // slice and is valid and aligned for a `u8` read. Volatile, so the
    // read is not optimised away.
    unsafe { std::ptr::read_volatile(bytes.as_ptr().add(i)) };
    i = if i < first { first } else { i + page };
  }
}

/// Reads every page of `region` into memory now, instead of when it is
/// first touched.
///
/// Works on any region or sub-region (the range is widened to whole
/// pages). Returns when every page is resident; the OS may still evict
/// pages later under memory pressure (see [`MemoryLock`]). Calls for
/// different parts of a large map can run on several threads at once to
/// keep more reads in flight.
pub fn preload(region: &Region) -> Result<()> {
  let bytes = region.bytes();
  if bytes.is_empty() {
    return Ok(());
  }
  // Only a hint that starts the reads; touching the pages does the work.
  imp::prefetch(bytes);
  touch(bytes);
  Ok(())
}

/// Bytes of `region` that are in RAM right now.
///
/// On Unix this is what `mincore` reports: pages in the page cache,
/// whether this process touched them or not. On Windows it is the part
/// of the region in this process's working set (`QueryWorkingSetEx`);
/// pages in the system's standby cache but outside the working set do
/// not count. A page counts only with the bytes of it inside the region,
/// so a fully resident region reports exactly its length. Platforms
/// other than Unix and Windows report 0.
pub fn resident_bytes(region: &Region) -> Result<u64> {
  let bytes = region.bytes();
  if bytes.is_empty() {
    return Ok(0);
  }
  let page = page_size();
  let start = bytes.as_ptr() as usize;
  let end = start + bytes.len();
  let mut total = 0u64;
  imp::resident_pages(bytes, &mut |addr| {
    let lo = addr.max(start);
    let hi = (addr + page).min(end);
    if hi > lo {
      total += (hi - lo) as u64;
    }
  })?;
  Ok(total)
}

/// Bytes currently locked in RAM by every [`MemoryLock`] in this
/// process, counted in whole pages.
pub fn locked_bytes() -> u64 {
  LOCKED.load(Ordering::Relaxed)
}

/// Pins the pages of a [`Region`] in RAM until dropped.
///
/// Keeps a clone of the region, so its memory stays mapped at least as
/// long as the lock. See the module docs for what it does per platform.
pub struct MemoryLock {
  region: Region,
  /// Bytes of whole pages locked; 0 for an empty region.
  len: usize,
}

impl MemoryLock {
  /// Locks every page of `region` in RAM, reading any page that is not
  /// resident yet first.
  ///
  /// Fails with [`Error::ResourceLimit`] when the process may not lock
  /// that much (`RLIMIT_MEMLOCK` on Unix, the working-set quota on
  /// Windows); the message names the limit, what this process already
  /// locks, and how to raise it. Other failures are [`Error::Io`].
  pub fn new(region: &Region) -> Result<MemoryLock> {
    let bytes = region.bytes();
    if bytes.is_empty() {
      return Ok(MemoryLock {
        region: region.clone(),
        len: 0,
      });
    }
    let (addr, len) = span(bytes);
    imp::lock(addr, len)?;
    Ok(MemoryLock {
      region: region.clone(),
      len,
    })
  }

  /// Bytes locked: the region's length rounded out to whole pages.
  pub fn bytes(&self) -> u64 {
    self.len as u64
  }
}

impl Drop for MemoryLock {
  fn drop(&mut self) {
    if self.len == 0 {
      return;
    }
    let (addr, len) = span(self.region.bytes());
    imp::unlock(addr, len);
  }
}

impl std::fmt::Debug for MemoryLock {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    f.debug_struct("MemoryLock")
      .field("bytes", &self.len)
      .finish()
  }
}

/// `n` bytes for people: `512.0 MiB (536870912 bytes)`.
pub fn human_bytes(n: u64) -> String {
  const UNITS: [&str; 5] = ["KiB", "MiB", "GiB", "TiB", "PiB"];
  if n < 1024 {
    return format!("{n} bytes");
  }
  let mut v = n as f64 / 1024.0;
  let mut u = 0;
  while v >= 1024.0 && u + 1 < UNITS.len() {
    v /= 1024.0;
    u += 1;
  }
  format!("{v:.1} {} ({n} bytes)", UNITS[u])
}

#[cfg(unix)]
pub(crate) use imp::willneed;

#[cfg(unix)]
mod imp {
  use super::{Error, LOCKED, Ordering, Result, human_bytes, span};

  pub(super) fn page_size() -> usize {
    // SAFETY: sysconf has no preconditions and only reads system state.
    let p = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if p > 0 { p as usize } else { 4096 }
  }

  /// Bytes per `madvise(MADV_WILLNEED)` call. Linux starts reading only
  /// the first read-ahead window of each call (at most the larger of the
  /// device's largest request and its read-ahead size, 128 KiB by
  /// default) and drops the rest, so a single call for a whole map reads
  /// almost nothing ahead and touching the pages then reads them one at
  /// a time (the vector file is advised `MADV_RANDOM`). Pieces of this
  /// size get all of the range read asynchronously, many requests in
  /// flight; measured on a cloud disk: 17 MB/s with one call per 8 MiB,
  /// see `crates/muninn-bench/results/2026-11-29-preload/`.
  const WILLNEED_PIECE: usize = 128 << 10;

  pub(super) fn prefetch(bytes: &[u8]) {
    // A failure only means no read-ahead.
    let _ = willneed(bytes);
  }

  /// `madvise(MADV_WILLNEED)` over the pages holding `bytes`, in pieces
  /// of [`WILLNEED_PIECE`]. Returns the first error.
  pub(crate) fn willneed(bytes: &[u8]) -> std::io::Result<()> {
    let (addr, len) = span(bytes);
    let mut at = 0;
    let mut first_error = None;
    while at < len {
      let n = WILLNEED_PIECE.min(len - at);
      // SAFETY: [addr + at, addr + at + n) lies inside the pages holding
      // `bytes`, all mapped because `bytes` is a live slice (piece and
      // page sizes are powers of two, so pieces start on page bounds).
      // MADV_WILLNEED never changes page contents.
      let rc = unsafe {
        libc::madvise((addr + at) as *mut libc::c_void, n, libc::MADV_WILLNEED)
      };
      if rc != 0 && first_error.is_none() {
        first_error = Some(std::io::Error::last_os_error());
      }
      at += n;
    }
    first_error.map_or(Ok(()), Err)
  }

  pub(super) fn resident_pages(
    bytes: &[u8],
    each: &mut dyn FnMut(usize),
  ) -> Result<()> {
    const CHUNK: usize = 1 << 16;
    let page = page_size();
    let (addr, len) = span(bytes);
    let pages = len / page;
    let mut vec = vec![0u8; pages.min(CHUNK)];
    let mut done = 0;
    while done < pages {
      let n = (pages - done).min(CHUNK);
      let at = addr + done * page;
      // SAFETY: [at, at + n pages) lies inside the pages holding `bytes`,
      // which are mapped because `bytes` is a live slice; `vec` has room
      // for one byte per page. mincore only reads page tables.
      let rc = unsafe {
        libc::mincore(
          at as *mut libc::c_void,
          n * page,
          vec.as_mut_ptr().cast(),
        )
      };
      if rc != 0 {
        return Err(std::io::Error::last_os_error().into());
      }
      for (i, v) in vec[..n].iter().enumerate() {
        if v & 1 != 0 {
          each(at + i * page);
        }
      }
      done += n;
    }
    Ok(())
  }

  /// The soft `RLIMIT_MEMLOCK`, or `None` if unlimited or unknown.
  fn memlock_limit() -> Option<u64> {
    let mut r = libc::rlimit {
      rlim_cur: 0,
      rlim_max: 0,
    };
    // SAFETY: getrlimit writes one rlimit into the valid `r`.
    let rc = unsafe { libc::getrlimit(libc::RLIMIT_MEMLOCK, &mut r) };
    if rc != 0 || r.rlim_cur == libc::RLIM_INFINITY {
      return None;
    }
    // `rlim_t` is not 64 bits on every Unix.
    #[allow(clippy::unnecessary_cast)]
    Some(r.rlim_cur as u64)
  }

  pub(super) fn lock(addr: usize, len: usize) -> Result<()> {
    // SAFETY: [addr, addr + len) is the page span of a live slice (see
    // `MemoryLock::new`), so it is mapped; mlock only pins those pages
    // and never changes their contents.
    let rc = unsafe { libc::mlock(addr as *const libc::c_void, len) };
    if rc == 0 {
      LOCKED.fetch_add(len as u64, Ordering::Relaxed);
      return Ok(());
    }
    let e = std::io::Error::last_os_error();
    match e.raw_os_error() {
      Some(libc::ENOMEM | libc::EPERM | libc::EAGAIN) => {
        Err(Error::ResourceLimit(limit_message(len as u64, &e)))
      }
      _ => Err(e.into()),
    }
  }

  pub(super) fn unlock(addr: usize, len: usize) {
    // SAFETY: the same span that `lock` pinned; the map is still alive
    // because the `MemoryLock` holds a clone of its region.
    let _ = unsafe { libc::munlock(addr as *const libc::c_void, len) };
    LOCKED.fetch_sub(len as u64, Ordering::Relaxed);
  }

  /// The message of a lock refused for lack of `RLIMIT_MEMLOCK`.
  pub(super) fn limit_message(len: u64, e: &std::io::Error) -> String {
    let held = LOCKED.load(Ordering::Relaxed);
    let limit = match memlock_limit() {
      Some(l) => human_bytes(l),
      None => "unlimited".to_string(),
    };
    format!(
      "locking {} in RAM failed ({e}). The limit on memory the process may \
       lock (RLIMIT_MEMLOCK) is {limit}, and muninn already holds {} \
       locked in it. Raise \
       the limit (unlimited is simplest): `ulimit -l unlimited` in the \
       shell that starts the program, `LimitMEMLOCK=infinity` in its \
       systemd unit, `--ulimit memlock=-1:-1` for `docker run`, or a \
       `memlock` line in /etc/security/limits.conf; or give the process \
       the CAP_IPC_LOCK capability, which lifts the limit",
      human_bytes(len),
      human_bytes(held),
    )
  }
}

#[cfg(windows)]
mod imp {
  use std::sync::Mutex;

  use windows_sys::Win32::Foundation::{
    ERROR_COMMITMENT_LIMIT, ERROR_NO_SYSTEM_RESOURCES, ERROR_NOT_ENOUGH_MEMORY,
    ERROR_PRIVILEGE_NOT_HELD, ERROR_WORKING_SET_QUOTA,
  };
  use windows_sys::Win32::System::Memory::{
    GetProcessWorkingSetSizeEx, PrefetchVirtualMemory,
    QUOTA_LIMITS_HARDWS_MAX_DISABLE, QUOTA_LIMITS_HARDWS_MIN_DISABLE,
    SetProcessWorkingSetSizeEx, VirtualLock, VirtualUnlock,
    WIN32_MEMORY_RANGE_ENTRY,
  };
  use windows_sys::Win32::System::ProcessStatus::{
    PSAPI_WORKING_SET_EX_INFORMATION, QueryWorkingSetEx,
  };
  use windows_sys::Win32::System::SystemInformation::{
    GetSystemInfo, SYSTEM_INFO,
  };
  use windows_sys::Win32::System::Threading::GetCurrentProcess;

  use super::{Error, LOCKED, Ordering, Result, human_bytes, span};

  pub(super) fn page_size() -> usize {
    // SAFETY: SYSTEM_INFO is plain data; GetSystemInfo fills it in.
    let mut si: SYSTEM_INFO = unsafe { std::mem::zeroed() };
    // SAFETY: `si` is a valid, writable SYSTEM_INFO.
    unsafe { GetSystemInfo(&mut si) };
    if si.dwPageSize > 0 {
      si.dwPageSize as usize
    } else {
      4096
    }
  }

  pub(super) fn prefetch(bytes: &[u8]) {
    let (addr, len) = span(bytes);
    let entry = WIN32_MEMORY_RANGE_ENTRY {
      VirtualAddress: addr as *mut core::ffi::c_void,
      NumberOfBytes: len,
    };
    // SAFETY: one valid range entry covering mapped pages of a live
    // slice; prefetching only reads them in. A failure (older Windows,
    // memory pressure) only means no read-ahead.
    let _ = unsafe { PrefetchVirtualMemory(GetCurrentProcess(), 1, &entry, 0) };
  }

  pub(super) fn resident_pages(
    bytes: &[u8],
    each: &mut dyn FnMut(usize),
  ) -> Result<()> {
    const CHUNK: usize = 4096;
    let page = page_size();
    let (addr, len) = span(bytes);
    let pages = len / page;
    let mut info: Vec<PSAPI_WORKING_SET_EX_INFORMATION> =
      vec![Default::default(); pages.min(CHUNK)];
    let mut done = 0;
    while done < pages {
      let n = (pages - done).min(CHUNK);
      for (i, e) in info[..n].iter_mut().enumerate() {
        e.VirtualAddress = (addr + (done + i) * page) as *mut _;
      }
      let cb =
        (n * std::mem::size_of::<PSAPI_WORKING_SET_EX_INFORMATION>()) as u32;
      // SAFETY: `info` holds `n` initialised entries, `cb` bytes in all;
      // QueryWorkingSetEx only writes their attribute fields.
      let ok = unsafe {
        QueryWorkingSetEx(GetCurrentProcess(), info.as_mut_ptr().cast(), cb)
      };
      if ok == 0 {
        return Err(std::io::Error::last_os_error().into());
      }
      for e in &info[..n] {
        // SAFETY: every bit pattern of the union is a valid usize.
        let flags = unsafe { e.VirtualAttributes.Flags };
        // Bit 0: Valid, the page is in the working set.
        if flags & 1 != 0 {
          each(e.VirtualAddress as usize);
        }
      }
      done += n;
    }
    Ok(())
  }

  /// Working-set sizes before muninn raised them, while any lock lives.
  static BASE: Mutex<Option<(usize, usize)>> = Mutex::new(None);

  /// Room beyond the locked bytes: Windows keeps a few pages of the
  /// minimum working set for itself.
  const MARGIN: usize = 4 << 20;

  /// Sets the working set to the base sizes plus `locked` bytes (plus
  /// [`MARGIN`]), or back to the base sizes when `locked` is zero.
  fn set_working_set(
    base: &mut Option<(usize, usize)>,
    locked: usize,
  ) -> std::io::Result<()> {
    // SAFETY: the pseudo handle of the current process needs no closing.
    let h = unsafe { GetCurrentProcess() };
    let (min, max) = match *base {
      Some(b) => b,
      None => {
        let (mut min, mut max, mut flags) = (0usize, 0usize, 0u32);
        // SAFETY: three valid out pointers.
        let ok = unsafe {
          GetProcessWorkingSetSizeEx(h, &mut min, &mut max, &mut flags)
        };
        if ok == 0 {
          return Err(std::io::Error::last_os_error());
        }
        *base = Some((min, max));
        (min, max)
      }
    };
    let (new_min, new_max) = if locked == 0 {
      (min, max)
    } else {
      let extra = locked + MARGIN;
      (min + extra, max.max(min) + extra)
    };
    // SAFETY: plain sizes for the current process. The limits are soft
    // (MIN/MAX_DISABLE), so Windows may still trim beyond them, but
    // never locked pages.
    let ok = unsafe {
      SetProcessWorkingSetSizeEx(
        h,
        new_min,
        new_max,
        QUOTA_LIMITS_HARDWS_MIN_DISABLE | QUOTA_LIMITS_HARDWS_MAX_DISABLE,
      )
    };
    if ok == 0 {
      return Err(std::io::Error::last_os_error());
    }
    if locked == 0 {
      *base = None;
    }
    Ok(())
  }

  fn is_limit(e: &std::io::Error) -> bool {
    matches!(
      e.raw_os_error().map(|c| c as u32),
      Some(
        ERROR_WORKING_SET_QUOTA
          | ERROR_NO_SYSTEM_RESOURCES
          | ERROR_NOT_ENOUGH_MEMORY
          | ERROR_COMMITMENT_LIMIT
          | ERROR_PRIVILEGE_NOT_HELD
      )
    )
  }

  fn to_error(len: u64, e: std::io::Error) -> Error {
    if is_limit(&e) {
      Error::ResourceLimit(limit_message(len, &e))
    } else {
      e.into()
    }
  }

  pub(super) fn lock(addr: usize, len: usize) -> Result<()> {
    let mut base = BASE.lock().unwrap_or_else(|e| e.into_inner());
    let held = LOCKED.load(Ordering::Relaxed) as usize;
    set_working_set(&mut base, held + len)
      .map_err(|e| to_error(len as u64, e))?;
    // SAFETY: [addr, addr + len) is the page span of a live slice (see
    // `MemoryLock::new`), so it is committed, mapped memory; VirtualLock
    // only pins it.
    let ok = unsafe { VirtualLock(addr as *const core::ffi::c_void, len) };
    if ok == 0 {
      let e = std::io::Error::last_os_error();
      let _ = set_working_set(&mut base, held);
      return Err(to_error(len as u64, e));
    }
    LOCKED.fetch_add(len as u64, Ordering::Relaxed);
    Ok(())
  }

  pub(super) fn unlock(addr: usize, len: usize) {
    let mut base = BASE.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: the same span that `lock` pinned; the map is still alive
    // because the `MemoryLock` holds a clone of its region.
    let _ = unsafe { VirtualUnlock(addr as *const core::ffi::c_void, len) };
    let held = LOCKED.fetch_sub(len as u64, Ordering::Relaxed) as usize - len;
    let _ = set_working_set(&mut base, held);
  }

  /// The message of a lock refused for lack of working set.
  pub(super) fn limit_message(len: u64, e: &std::io::Error) -> String {
    let held = LOCKED.load(Ordering::Relaxed);
    format!(
      "locking {} in RAM failed ({e}). muninn already holds {} locked in \
       this process, and Windows would not raise the process's working \
       set to {} so it can lock more: there is not enough free physical \
       memory, or the account lacks the \"Increase a process working \
       set\" privilege (SeIncreaseWorkingSetPrivilege, which every user \
       has by default). Free memory, add RAM, or keep less data locked",
      human_bytes(len),
      human_bytes(held),
      human_bytes(held + len),
    )
  }
}

#[cfg(not(any(unix, windows)))]
mod imp {
  use super::{Error, Result};

  pub(super) fn page_size() -> usize {
    4096
  }

  pub(super) fn prefetch(_bytes: &[u8]) {}

  pub(super) fn resident_pages(
    _bytes: &[u8],
    _each: &mut dyn FnMut(usize),
  ) -> Result<()> {
    Ok(())
  }

  pub(super) fn lock(_addr: usize, _len: usize) -> Result<()> {
    Err(Error::ResourceLimit(
      "locking memory is not supported on this platform".into(),
    ))
  }

  pub(super) fn unlock(_addr: usize, _len: usize) {}
}

#[cfg(test)]
mod tests {
  use super::*;
  use muninn_core::AlignedBuf;

  fn heap(len: usize) -> Region {
    let mut b = AlignedBuf::new();
    b.extend_from_slice(&vec![3u8; len]);
    Region::new(b)
  }

  #[test]
  fn span_covers_whole_pages() {
    let p = page_size();
    assert!(p.is_power_of_two());
    let r = heap(5 * p);
    let base = r.bytes().as_ptr() as usize;
    let s = r.slice(p + 1..2 * p + 2).unwrap();
    let (addr, len) = span(s.bytes());
    assert_eq!(addr % p, 0);
    assert_eq!(len % p, 0);
    assert!(addr <= base + p + 1);
    assert!(addr + len >= base + 2 * p + 2);
    assert!(len <= 3 * p);
  }

  #[test]
  fn human_bytes_reads_well() {
    assert_eq!(human_bytes(0), "0 bytes");
    assert_eq!(human_bytes(1023), "1023 bytes");
    assert_eq!(human_bytes(1536), "1.5 KiB (1536 bytes)");
    assert_eq!(human_bytes(512 << 20), "512.0 MiB (536870912 bytes)");
  }

  /// Heap memory is resident once written, so after `preload` a region
  /// and every unaligned sub-region report exactly their length.
  #[test]
  fn resident_bytes_of_written_heap_memory_is_its_length() {
    let p = page_size();
    let r = heap(7 * p + 13);
    preload(&r).unwrap();
    assert_eq!(resident_bytes(&r).unwrap(), r.len() as u64);
    for (a, b) in [(1, 2), (5, p + 9), (p - 1, 3 * p + 1), (0, 7 * p + 13)] {
      let s = r.slice(a..b).unwrap();
      assert_eq!(resident_bytes(&s).unwrap(), (b - a) as u64, "{a}..{b}");
    }
    assert_eq!(resident_bytes(&r.slice(4..4).unwrap()).unwrap(), 0);
  }
}
