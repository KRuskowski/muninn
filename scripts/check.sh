#!/usr/bin/env bash
# Formatting, lints and tests for the whole workspace. Run before commit.
set -euo pipefail
cd "$(dirname "$0")/.."
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-8}"
# The embedding tests run on ONNX Runtime: Microsoft's release, pinned
# and checked (scripts/onnxruntime.pins), fetched once into the target
# directory unless ORT_DYLIB_PATH names a library already.
if [ -z "${ORT_DYLIB_PATH:-}" ]; then
  ORT_DYLIB_PATH=$(python3 scripts/fetch-onnxruntime.py fetch \
    "${CARGO_TARGET_DIR:-target}/onnxruntime")
  export ORT_DYLIB_PATH
fi
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
# The workspace builds muninn-db with its `embed` feature (the server
# turns it on); check the library as it is by default too, and
# muninn-embed without its model runtime.
cargo clippy -p muninn-db --all-targets -- -D warnings
cargo clippy -p muninn-embed --no-default-features --all-targets -- -D warnings
cargo test --workspace
cargo test -p muninn-db --test embed
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --quiet
