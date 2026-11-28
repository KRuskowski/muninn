#!/usr/bin/env bash
# Builds the user guide (book/) and runs every sample it shows against a
# real muninn. Needs mdbook (the version in .github/workflows/docs.yml;
# set MDBOOK to its path if it is not on PATH) and python3. The Python
# samples run too when the muninn_db package is installed for that
# python3 (for example `pip install ./python` in a virtual environment).
set -euo pipefail
cd "$(dirname "$0")/.."
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-8}"
mdbook="${MDBOOK:-mdbook}"

cargo build -p muninn-server -p muninn-db --bins --examples
# MUNINN_REQUIRE_PYTHON=1 makes a missing muninn_db an error (CI sets it).
python3 book/tests/samples.py --bin target/debug \
  ${MUNINN_REQUIRE_PYTHON:+--require-python}

rm -rf book/build
log=$(mktemp)
"$mdbook" build book 2>&1 | tee "$log"
if grep -E '\b(WARN|ERROR)\b' "$log" >/dev/null; then
  echo "mdbook reported warnings or errors" >&2
  exit 1
fi
rm -f "$log"
python3 book/tests/links.py book/build
