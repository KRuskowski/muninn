"""Exceptions raised by muninn_db.

Every error muninn reports is a `MuninnError`. Most also derive from the
built-in exception that fits, so code that catches `ValueError`,
`LookupError` or `OSError` keeps working:

    MuninnError
    ├── InvalidArgumentError  (also ValueError)
    │   └── ReadOnlyError
    ├── NotFoundError         (also LookupError)
    ├── AlreadyExistsError
    ├── CorruptionError
    ├── UnsupportedError
    ├── UnavailableError
    ├── ResourceLimitError
    ├── DatabaseClosedError   (also ValueError)
    ├── ForkedProcessError    (also RuntimeError)
    └── StorageError          (also OSError)
        └── DatabaseLockedError

Wrong Python types (a float where an id is expected) raise `TypeError`.
"""

__all__ = [
  "MuninnError",
  "InvalidArgumentError",
  "ReadOnlyError",
  "NotFoundError",
  "AlreadyExistsError",
  "CorruptionError",
  "UnsupportedError",
  "UnavailableError",
  "ResourceLimitError",
  "DatabaseClosedError",
  "ForkedProcessError",
  "StorageError",
  "DatabaseLockedError",
]

class MuninnError(Exception):
  """Base class of every muninn error."""

class InvalidArgumentError(MuninnError, ValueError):
  """A value muninn cannot use: a wrong vector dimension, an invalid
  schema or filter, an undeclared text or filter field, a negative id."""

class ReadOnlyError(InvalidArgumentError):
  """A write (upsert, delete, write, flush, compact, creating or dropping
  a collection) to a database opened with `read_only=True`."""

class NotFoundError(MuninnError, LookupError):
  """An unknown collection (or a collection dropped meanwhile)."""

class AlreadyExistsError(MuninnError):
  """Creating a collection whose name is taken."""

class CorruptionError(MuninnError):
  """Damaged files, for example a collection that could not be opened."""

class UnsupportedError(MuninnError):
  """Data written by a newer version of muninn. Nothing was changed on
  disk: open it with that version (or a newer one) again."""

class UnavailableError(MuninnError):
  """A collection that stopped accepting writes after a disk failure.
  Reopening the database recovers every acknowledged write."""

class ResourceLimitError(MuninnError):
  """An operating system limit is too small for what was asked, for
  example the memory a process may lock in RAM (RLIMIT_MEMLOCK on Linux)
  when opening with `lock_memory=True`. The message says how much was
  needed and how to raise the limit. Nothing was changed on disk."""

class DatabaseClosedError(MuninnError, ValueError):
  """The database, or the collection's database, was closed."""

class ForkedProcessError(MuninnError, RuntimeError):
  """A Database (or Collection) used in a child process created with
  fork. The child has a copy of the parent's objects but not its
  background threads, so it cannot use them; open the database in the
  child instead (after the parent closed it: one process at a time), or
  start children with the "spawn" or "forkserver" method."""

class StorageError(MuninnError, OSError):
  """An operating system I/O error; `errno` is set when known."""

class DatabaseLockedError(StorageError):
  """The directory is open in another process (or another Database
  object in this one)."""
