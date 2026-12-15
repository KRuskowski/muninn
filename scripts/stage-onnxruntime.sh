#!/usr/bin/env bash
# Puts the ONNX Runtime library muninn ships into DEST, for a package
# that bundles it (a release archive, a wheel): Microsoft's release for
# PLATFORM (default: this machine's), as pinned and verified by
# scripts/fetch-onnxruntime.py, with its licence and notices. On Windows
# it adds the Visual C++ runtime DLLs onnxruntime.dll needs
# (MSVCP140.dll, VCRUNTIME140.dll and their _1 parts), copied from the
# Visual Studio installation's redistributable folder, so the package
# works without the Visual C++ Redistributable installed.
#
# usage: scripts/stage-onnxruntime.sh DEST [PLATFORM]
set -euo pipefail
cd "$(dirname "$0")/.."

[ $# -ge 1 ] || {
  echo "usage: scripts/stage-onnxruntime.sh DEST [PLATFORM]" >&2
  exit 2
}
dest=$1
python=$(command -v python3 || command -v python)
args=(fetch "$dest" --cache "${RUNNER_TEMP:-${TMPDIR:-/tmp}}/onnxruntime-archives")
[ $# -ge 2 ] && args+=(--platform "$2")
lib=$("$python" scripts/fetch-onnxruntime.py "${args[@]}")
echo "stage-onnxruntime: $lib"

case "$(uname -s)" in
  MINGW* | MSYS* | CYGWIN*)
    vswhere="/c/Program Files (x86)/Microsoft Visual Studio/Installer/vswhere.exe"
    vs=$("$vswhere" -latest -products '*' -property installationPath)
    vs=$(cygpath -u "$vs")
    crt=$(find "$vs/VC/Redist/MSVC" -type d -path '*/x64/Microsoft.VC14*.CRT' |
      sort -V | tail -1)
    [ -n "$crt" ] || {
      echo "stage-onnxruntime: no Visual C++ runtime under $vs" >&2
      exit 1
    }
    for dll in msvcp140.dll msvcp140_1.dll vcruntime140.dll vcruntime140_1.dll; do
      cp "$crt/$dll" "$dest/"
    done
    echo "stage-onnxruntime: Visual C++ runtime from $crt"
    ;;
esac
