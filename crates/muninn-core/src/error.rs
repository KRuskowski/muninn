use std::fmt;

/// Result alias used across muninn.
pub type Result<T, E = Error> = std::result::Result<T, E>;

/// Every error muninn reports. More kinds may be added in later
/// versions, so a `match` on it needs a catch-all arm.
#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
  /// An operating system I/O error.
  Io(std::io::Error),
  /// On-disk data failed validation: bad magic, checksum or bounds.
  Corrupt(String),
  /// A caller passed something unusable.
  InvalidArgument(String),
  /// A vector had the wrong number of dimensions.
  DimensionMismatch {
    /// Dimensions the collection or index was created with.
    expected: usize,
    /// Dimensions of the vector passed in.
    got: usize,
  },
  /// A named thing (collection, document, field) does not exist.
  NotFound(String),
  /// A named thing already exists.
  AlreadyExists(String),
  /// The target cannot serve the request right now, for example a
  /// collection that refuses writes after a background failure until it
  /// is reopened. Retrying after recovery may succeed.
  Unavailable(String),
  /// On-disk data is in a format this version cannot read, typically a
  /// file written by a newer version of muninn. Nothing was changed on
  /// disk: open the data with the newer version again.
  Unsupported(String),
  /// An operating system limit is too small for what was asked, for
  /// example the amount of memory a process may lock in RAM
  /// (`RLIMIT_MEMLOCK` on Linux) when opening with
  /// `Options::lock_memory`. Nothing was changed on disk. The message
  /// names the limit, how much was needed and how to raise it.
  ResourceLimit(String),
}

impl Error {
  /// An [`Error::Corrupt`] with message `msg`.
  pub fn corrupt(msg: impl Into<String>) -> Self {
    Self::Corrupt(msg.into())
  }

  /// An [`Error::InvalidArgument`] with message `msg`.
  pub fn invalid(msg: impl Into<String>) -> Self {
    Self::InvalidArgument(msg.into())
  }

  /// An [`Error::Unsupported`] for a file of `kind` (for example
  /// `"manifest"`) at format `version`, when this build reads versions up
  /// to `newest` and the file's checksum is intact.
  pub fn newer_format(kind: &str, version: u32, newest: u32) -> Self {
    Self::Unsupported(format!(
      "{kind} format version {version} is newer than this version of \
       muninn can read (up to {newest}); it was written by a newer muninn"
    ))
  }

  /// Like [`Error::newer_format`], for a file whose checksum was not
  /// verified (large files are not read completely on open), so the
  /// version field itself may be damaged.
  pub fn newer_format_unverified(
    kind: &str,
    version: u32,
    newest: u32,
  ) -> Self {
    Self::Unsupported(format!(
      "{kind} format version {version} is newer than this version of \
       muninn can read (up to {newest}): the file was written by a newer \
       muninn, or it is damaged"
    ))
  }
}

impl fmt::Display for Error {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match self {
      Self::Io(e) => write!(f, "I/O error: {e}"),
      Self::Corrupt(m) => write!(f, "corrupt data: {m}"),
      Self::InvalidArgument(m) => write!(f, "invalid argument: {m}"),
      Self::DimensionMismatch { expected, got } => write!(
        f,
        "vector has {got} dimensions, collection expects {expected}"
      ),
      Self::NotFound(m) => write!(f, "not found: {m}"),
      Self::AlreadyExists(m) => write!(f, "already exists: {m}"),
      Self::Unavailable(m) => write!(f, "unavailable: {m}"),
      Self::Unsupported(m) => write!(f, "unsupported: {m}"),
      Self::ResourceLimit(m) => write!(f, "resource limit: {m}"),
    }
  }
}

impl std::error::Error for Error {
  fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
    match self {
      Self::Io(e) => Some(e),
      _ => None,
    }
  }
}

impl From<std::io::Error> for Error {
  fn from(e: std::io::Error) -> Self {
    Self::Io(e)
  }
}
