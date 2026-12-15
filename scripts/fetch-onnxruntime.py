#!/usr/bin/env python3
"""Fetches the ONNX Runtime library muninn ships, as pinned in
scripts/onnxruntime.pins: Microsoft's release archive for the platform,
checked against its SHA-256, unpacked to the library alone (under the
name muninn looks for: libonnxruntime.so, onnxruntime.dll) with
Microsoft's licence and third-party notices beside it.

  python scripts/fetch-onnxruntime.py fetch DEST [--platform linux-x64]

prints the library's path. The archive is kept in DEST/.archives (or
--cache DIR), so a second run downloads nothing. Builds, packages and CI jobs use it;
`ORT_DYLIB_PATH=$(python scripts/fetch-onnxruntime.py fetch target/ort)` lets
the tests find the library.
"""

import argparse
import hashlib
import io
import os
import pathlib
import platform
import shutil
import sys
import tarfile
import urllib.request
import zipfile

PINS = pathlib.Path(__file__).with_name("onnxruntime.pins")

def pins():
  out = {}
  for line in PINS.read_text().splitlines():
    line = line.strip()
    if not line or line.startswith("#"):
      continue
    name, version, sha, url = line.split()
    out[name] = {"version": version, "sha256": sha, "url": url}
  return out

def this_platform():
  machine = platform.machine().lower()
  arch = {"x86_64": "x64", "amd64": "x64", "aarch64": "aarch64",
          "arm64": "aarch64"}.get(machine)
  osname = {"linux": "linux", "win32": "win"}.get(sys.platform)
  if arch is None or osname is None:
    sys.exit(f"fetch-onnxruntime.py: no pinned ONNX Runtime for {sys.platform} "
             f"{machine}")
  return f"{osname}-{arch}"

def library_name(plat):
  return "onnxruntime.dll" if plat.startswith("win") else "libonnxruntime.so"

def fetch(dest, plat, cache=None):
  pin = pins()[plat]
  dest.mkdir(parents=True, exist_ok=True)
  cache = cache or dest / ".archives"
  cache.mkdir(parents=True, exist_ok=True)
  archive = cache / pin["url"].rsplit("/", 1)[1]
  if not archive.exists() or _sha256(archive.read_bytes()) != pin["sha256"]:
    print(f"fetch-onnxruntime.py: downloading {pin['url']}", file=sys.stderr)
    req = urllib.request.Request(pin["url"],
                                 headers={"User-Agent": "muninn-build"})
    with urllib.request.urlopen(req, timeout=300) as r:
      data = r.read()
    got = _sha256(data)
    if got != pin["sha256"]:
      sys.exit(f"fetch-onnxruntime.py: {pin['url']} has SHA-256 {got}, expected "
               f"{pin['sha256']}; nothing was kept")
    tmp = archive.with_suffix(".part")
    tmp.write_bytes(data)
    os.replace(tmp, archive)
  top = archive.name.removesuffix(".tgz").removesuffix(".zip")
  lib = library_name(plat)
  members = {
    f"{top}/lib/" + (lib if plat.startswith("win")
                     else f"libonnxruntime.so.{pin['version']}"): lib,
    f"{top}/LICENSE": "ONNXRUNTIME-LICENSE.txt",
    f"{top}/ThirdPartyNotices.txt": "ONNXRUNTIME-ThirdPartyNotices.txt",
  }
  for name, data in _extract(archive, members.keys()):
    out = dest / members[name]
    tmp = out.with_name(out.name + ".part")
    tmp.write_bytes(data)
    os.replace(tmp, out)
  (dest / "ONNXRUNTIME-VERSION.txt").write_text(
      f"ONNX Runtime {pin['version']} ({plat}), from {pin['url']}, "
      f"archive SHA-256 {pin['sha256']}\n")
  return dest / lib

def _extract(archive, names):
  names = set(names)
  found = []
  if archive.suffix == ".zip":
    with zipfile.ZipFile(archive) as z:
      for n in names:
        found.append((n, z.read(n)))
  else:
    with tarfile.open(archive, "r:gz") as t:
      for m in t.getmembers():
        if m.name in names and m.isfile():
          found.append((m.name, t.extractfile(m).read()))
  missing = names - {n for n, _ in found}
  if missing:
    sys.exit(f"fetch-onnxruntime.py: {archive.name} lacks {sorted(missing)}")
  return found

def _sha256(data):
  return hashlib.sha256(data).hexdigest()

def main():
  ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  sub = ap.add_subparsers(dest="cmd", required=True)
  f = sub.add_parser("fetch", help="fetch, verify and unpack the library")
  f.add_argument("dest", type=pathlib.Path)
  f.add_argument("--platform", choices=sorted(pins()),
                 help="default: this machine's")
  f.add_argument("--cache", type=pathlib.Path,
                 help="where to keep the archive (default: DEST/.archives)")
  sub.add_parser("version", help="print the pinned version")
  a = ap.parse_args()
  if a.cmd == "version":
    print(next(iter(pins().values()))["version"])
    return
  lib = fetch(a.dest, a.platform or this_platform(), a.cache)
  print(lib.resolve())

if __name__ == "__main__":
  main()
