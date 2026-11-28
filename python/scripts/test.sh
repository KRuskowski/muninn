#!/usr/bin/env bash
# Builds the extension into the active virtual environment (or $VENV)
# and runs the Python tests. Extra arguments go to pytest.
#
#   python -m venv ~/venvs/muninn && ~/venvs/muninn/bin/pip install \
#     maturin numpy pytest
#   VENV=~/venvs/muninn python/scripts/test.sh -x
#
# The extension is built optimised (the engine is slow without
# optimisation) but without the release profile's link-time
# optimisation, which only matters for published wheels, and in its own
# target directory so it does not invalidate `cargo` builds.
set -euo pipefail
cd "$(dirname "$0")/.."
# The wheel ships python/LICENSE (maturin cannot reach ../LICENSE).
cmp -s LICENSE ../LICENSE || { echo "python/LICENSE differs from LICENSE" >&2; exit 1; }
if [ -n "${VENV:-}" ]; then
  export VIRTUAL_ENV="$VENV" PATH="$VENV/bin:$PATH"
fi
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$PWD/../target/python}"
CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 \
  maturin develop --release ${MATURIN_ARGS:-}
python -m pytest "$@"
