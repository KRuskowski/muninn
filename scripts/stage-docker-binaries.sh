#!/usr/bin/env bash
# Puts the Linux release binaries, and the ONNX Runtime library the
# archives ship beside them, where the Dockerfile's prebuilt stage
# expects them (dist/docker/<arch>/) and checks that each is built for
# its architecture: the arm64 smoke test runs under emulation on an
# x86-64 machine, where a wrong-architecture binary could go unnoticed.
#
# usage: scripts/stage-docker-binaries.sh ARTIFACT_DIR VERSION
#   ARTIFACT_DIR holds muninn-VERSION-<target>.tar.gz for both targets.
set -euo pipefail
cd "$(dirname "$0")/.."

[ $# -eq 2 ] || {
  echo "usage: scripts/stage-docker-binaries.sh ARTIFACT_DIR VERSION" >&2
  exit 2
}
artifacts=$1
version=$2
for spec in "amd64 x86_64 x86-64" "arm64 aarch64 ARM aarch64"; do
  read -r arch target want <<<"$spec"
  dir=muninn-$version-$target-unknown-linux-gnu
  mkdir -p "dist/docker/$arch"
  tar -xzf "$artifacts/$dir.tar.gz" -C "dist/docker/$arch" \
    --strip-components=1 "$dir/muninn" "$dir/libonnxruntime.so" \
    "$dir/ONNXRUNTIME-LICENSE.txt" "$dir/ONNXRUNTIME-ThirdPartyNotices.txt"
  info=$(file -b "dist/docker/$arch/muninn")
  echo "$arch: $info"
  case $info in
    "ELF 64-bit LSB pie executable, $want,"*) ;;
    *)
      echo "stage-docker-binaries: the $arch binary is not $want" >&2
      exit 1
      ;;
  esac
  info=$(file -b "dist/docker/$arch/libonnxruntime.so")
  echo "$arch: libonnxruntime.so: $info"
  case $info in
    "ELF 64-bit LSB shared object, $want,"*) ;;
    *)
      echo "stage-docker-binaries: the $arch ONNX Runtime is not $want" >&2
      exit 1
      ;;
  esac
done
