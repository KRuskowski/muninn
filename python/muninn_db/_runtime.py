"""Finds the ONNX Runtime library the embedding models run on.

The wheels ship Microsoft's release library in muninn_db/onnxruntime/
(pinned in scripts/onnxruntime.pins). A package built from source has
none there; then the library of the `onnxruntime` Python package is
used if that is installed. ORT_DYLIB_PATH, when set, overrides both.
"""

import os
import pathlib
import sys

def _bundled():
  d = pathlib.Path(__file__).with_name("onnxruntime")
  name = "onnxruntime.dll" if sys.platform == "win32" else "libonnxruntime.so"
  lib = d / name
  if not lib.is_file():
    return None
  if sys.platform == "win32":
    # onnxruntime.dll needs the Visual C++ runtime; the wheel ships it
    # beside the library, and loading it first lets Windows find it
    # (a DLL's own directory is not searched for its dependencies).
    import ctypes
    for dep in ("vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll",
                "msvcp140_1.dll"):
      if (d / dep).is_file():
        try:
          ctypes.WinDLL(str(d / dep))
        except OSError:
          pass
  return lib

def _from_onnxruntime_package():
  import importlib.util
  spec = importlib.util.find_spec("onnxruntime")
  if spec is None or not spec.submodule_search_locations:
    return None
  capi = pathlib.Path(list(spec.submodule_search_locations)[0]) / "capi"
  if sys.platform == "win32":
    found = [capi / "onnxruntime.dll"]
  else:
    found = sorted(capi.glob("libonnxruntime.so*"))
  return next((p for p in found if p.is_file()), None)

def library():
  """The ONNX Runtime library muninn will load, or None (then muninn
  tries ORT_DYLIB_PATH and the system's library search)."""
  if os.environ.get("ORT_DYLIB_PATH"):
    return pathlib.Path(os.environ["ORT_DYLIB_PATH"])
  return _bundled() or _from_onnxruntime_package()

def setup(set_path):
  lib = library()
  if lib is not None and not os.environ.get("ORT_DYLIB_PATH"):
    set_path(str(lib))
