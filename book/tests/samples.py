#!/usr/bin/env python3
"""Runs every sample the user guide shows and compares its output.

The guide includes its commands and their output from book/samples/, so
what this script checks is exactly what readers see:

- http/, security/, access/, ops/, mcp/: shell commands (mostly curl) run in order
  against a real `muninn serve` on a free port; `00-serve.sh` starts the
  server.
- cli/: `muninn` commands run in order in a fresh directory.
- filters/: each `NN-*.json` filter is used in a search of the products
  in `products.jsonl`; the matching ids must equal `NN-*.ids`.
- rust/: `<name>.out` is the output of `cargo run --example <name>` of
  the muninn-db crate (the examples themselves also run in cargo test).
- python/: Python samples; skipped unless `muninn_db` can be imported.
- cli-help/: `muninn [command] --help`, shown in the CLI reference
  (`auth.new-key.txt` is `muninn auth new-key --help`).
- The shell blocks of README.md and docs/API.md, run against a server.

`NN-name.sh` is compared with `NN-name.out`: as JSON values when the
output is JSON (keys `took_us`, `version` and `resident_bytes` are
ignored, numbers may differ by 1e-3), else as text, or with the regular
expression in `NN-name.re` when that exists. `--bless` writes the actual
outputs to the expected files instead (review them before committing).

usage: samples.py --bin DIR [--bless] [--require-python] [suite ...]
  DIR holds the `muninn` binary and examples/ (e.g. target/debug).
"""

import argparse
import json
import math
import os
import pathlib
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[2]
SAMPLES = ROOT / "book" / "samples"
# resident_bytes: how much of the data the OS has in RAM at that moment.
IGNORED_KEYS = {"took_us", "version", "resident_bytes"}
EXE = ".exe" if os.name == "nt" else ""


class Failure(Exception):
  pass


def free_port():
  with socket.socket() as s:
    s.bind(("127.0.0.1", 0))
    return s.getsockname()[1]


def json_values(text):
  """Parses `text` as one or more concatenated JSON values, or None."""
  dec = json.JSONDecoder()
  out, i, text = [], 0, text.strip()
  if not text or text[0] not in "{[":
    return None
  try:
    while i < len(text):
      v, i = dec.raw_decode(text, i)
      out.append(v)
      while i < len(text) and text[i].isspace():
        i += 1
  except ValueError:
    return None
  return out


def same(a, b, path="$"):
  """Raises Failure if JSON values a (actual) and b (expected) differ."""
  if isinstance(a, dict) and isinstance(b, dict):
    ka = set(a) - IGNORED_KEYS
    kb = set(b) - IGNORED_KEYS
    if ka != kb:
      raise Failure(f"{path}: keys {sorted(ka)} != expected {sorted(kb)}")
    for k in ka:
      same(a[k], b[k], f"{path}.{k}")
  elif isinstance(a, list) and isinstance(b, list):
    if len(a) != len(b):
      raise Failure(f"{path}: {len(a)} items, expected {len(b)}")
    for i, (x, y) in enumerate(zip(a, b)):
      same(x, y, f"{path}[{i}]")
  elif (isinstance(a, (int, float)) and isinstance(b, (int, float))
        and not isinstance(a, bool) and not isinstance(b, bool)):
    if not math.isclose(a, b, rel_tol=1e-3, abs_tol=1e-3):
      raise Failure(f"{path}: {a} != expected {b}")
  elif a != b:
    raise Failure(f"{path}: {a!r} != expected {b!r}")


def rounded(v):
  """`v` with floats rounded to 4 significant decimals, for --bless."""
  if isinstance(v, dict):
    return {k: rounded(x) for k, x in v.items()}
  if isinstance(v, list):
    return [rounded(x) for x in v]
  if isinstance(v, float):
    return float(f"{v:.4g}") if abs(v) < 1 else round(v, 4)
  return v


def fmt(v, indent=0, width=88):
  """JSON with small objects and arrays on one line, for reading."""
  flat = json.dumps(v, ensure_ascii=False)
  if len(flat) + indent <= width or not isinstance(v, (dict, list)) or not v:
    return flat
  pad = " " * (indent + 2)
  if isinstance(v, dict):
    items = [f"{pad}{json.dumps(k)}: {fmt(x, indent + 2, width)}"
             for k, x in v.items()]
    return "{\n" + ",\n".join(items) + "\n" + " " * indent + "}"
  items = [pad + fmt(x, indent + 2, width) for x in v]
  return "[\n" + ",\n".join(items) + "\n" + " " * indent + "]"


def pretty(values):
  return "\n".join(fmt(rounded(v)) for v in values) + "\n"


NUMBER = re.compile(r"-?\d+(?:\.\d+)?(?:e-?\d+)?")


def same_text(actual, expected):
  """Equal text, numbers equal within 2e-3 (scores printed rounded)."""
  a, e = actual.strip(), expected.strip()
  if NUMBER.split(a) != NUMBER.split(e):
    return False
  na, ne = NUMBER.findall(a), NUMBER.findall(e)
  return len(na) == len(ne) and all(
    math.isclose(float(x), float(y), rel_tol=2e-3, abs_tol=2e-3)
    for x, y in zip(na, ne))


def check_output(name, actual, out_file, re_file, bless):
  """Compares `actual` (stdout text) with the expected files."""
  if re_file.exists():
    pattern = re_file.read_text().strip()
    if not re.fullmatch(pattern, actual.strip(), re.S):
      raise Failure(f"{name}: output\n{actual}\ndoes not match {pattern!r}")
    return
  values = json_values(actual)
  if bless:
    out_file.write_text(pretty(values) if values is not None else actual)
    return
  if not out_file.exists():
    if actual.strip():
      raise Failure(f"{name}: printed output but {out_file.name} is missing")
    return
  expected = out_file.read_text()
  if values is not None:
    exp_values = json_values(expected)
    if exp_values is None:
      raise Failure(f"{name}: {out_file.name} is not JSON")
    try:
      same(values, exp_values)
    except Failure as e:
      raise Failure(f"{name}: {e}\nactual output:\n{actual}") from None
  elif not same_text(actual, expected):
    raise Failure(f"{name}: output\n{actual}\ndiffers from {out_file.name}:"
                  f"\n{expected}")


class Server:
  """`muninn serve` on a free port, started from a sample command."""

  def __init__(self, command, cwd, env):
    self.port = free_port()
    self.addr = f"127.0.0.1:{self.port}"
    words = command.strip().rstrip("&").split()
    env = dict(env)
    # Leading VAR=value words set the server's environment.
    while words and re.fullmatch(r"[A-Z_][A-Z0-9_]*=\S*", words[0]):
      k, v = words.pop(0).split("=", 1)
      env[k] = v
    cmd = " ".join(words) + f" --addr {self.addr}"
    self.log = open(cwd / "server.log", "w")
    self.proc = subprocess.Popen(["bash", "-c", "exec " + cmd], cwd=cwd,
                                 env=env, stdout=self.log,
                                 stderr=subprocess.STDOUT)
    deadline = time.time() + 30
    while time.time() < deadline:
      if self.proc.poll() is not None:
        raise Failure(f"server exited: {(cwd / 'server.log').read_text()}")
      try:
        urllib.request.urlopen(f"http://{self.addr}/v1/health", timeout=1)
        return
      except OSError:
        time.sleep(0.1)
    raise Failure("server did not start within 30 s")

  def substitute(self, text):
    return re.sub(r"(localhost|127\.0\.0\.1):7700", f"localhost:{self.port}",
                  text)

  def stop(self):
    """Ctrl-C, as a user would; the server must flush and exit cleanly."""
    self.proc.send_signal(signal.SIGINT)
    try:
      rc = self.proc.wait(timeout=60)
    finally:
      self.log.close()
    if rc != 0:
      raise Failure(f"server exited with status {rc} after Ctrl-C")


def run_shell(cmd, cwd, env):
  r = subprocess.run(["bash", "-euo", "pipefail", "-c", cmd], cwd=cwd,
                     env=env, capture_output=True, text=True, timeout=120)
  if r.returncode != 0:
    raise Failure(f"command failed ({r.returncode}):\n{cmd}\n{r.stderr}")
  return r.stdout


def fixtures(suite_dir, work):
  for f in suite_dir.iterdir():
    if f.suffix not in (".sh", ".out", ".re", ".ids"):
      shutil.copy(f, work / f.name)


def shell_suite(suite, env, bless):
  """Runs NN-*.sh in order; 00-serve.sh starts a server."""
  suite_dir = SAMPLES / suite
  steps = sorted(suite_dir.glob("[0-9][0-9]-*.sh"))
  with tempfile.TemporaryDirectory() as tmp:
    work = pathlib.Path(tmp)
    fixtures(suite_dir, work)
    server = None
    try:
      for step in steps:
        cmd = step.read_text()
        name = f"{suite}/{step.name}"
        if step.name.startswith("00-serve"):
          server = Server(cmd, work, env)
          continue
        if server:
          cmd = server.substitute(cmd)
        out = run_shell(cmd, work, env)
        check_output(name, out, step.with_suffix(".out"),
                     step.with_suffix(".re"), bless)
        print(f"ok   {name}")
    finally:
      if server:
        server.stop()


def filters_suite(env, bless):
  """Each filter in filters/NN-*.json against filters/products.jsonl."""
  suite_dir = SAMPLES / "filters"
  with tempfile.TemporaryDirectory() as tmp:
    work = pathlib.Path(tmp)
    fixtures(suite_dir, work)
    run_shell("muninn import -q --data data --collection products "
              "--create-schema schema.json products.jsonl", work, env)
    (work / "q.json").write_text("[1.0, 0.0]")
    for case in sorted(suite_dir.glob("[0-9][0-9]-*.json")):
      name = f"filters/{case.name}"
      r = subprocess.run(
        ["muninn", "search", "--data", "data", "--collection", "products",
         "--vector-file", "q.json", "-k", "100",
         "--filter", case.read_text()],
        cwd=work, env=env, capture_output=True, text=True, timeout=60)
      if r.returncode == 0:
        ids = sorted(str(h["id"]) for h in json.loads(r.stdout)["hits"])
        actual = " ".join(ids) if ids else "(none)"
      else:
        actual = r.stderr.strip()
      ids_file = case.with_suffix(".ids")
      if bless:
        ids_file.write_text(actual + "\n")
      elif actual != ids_file.read_text().strip():
        raise Failure(f"{name}: got {actual!r}, expected "
                      f"{ids_file.read_text().strip()!r}")
      print(f"ok   {name}")


def rust_suite(bin_dir, env, bless):
  """Output of each example named by rust/<name>.out."""
  for out_file in sorted((SAMPLES / "rust").glob("*.out")):
    exe = bin_dir / "examples" / (out_file.stem + EXE)
    if not exe.exists():
      raise Failure(f"{exe} is missing; build the muninn-db examples first")
    with tempfile.TemporaryDirectory() as tmp:
      r = subprocess.run([str(exe)], cwd=tmp, env=env, capture_output=True,
                         text=True, timeout=600)
    name = f"rust/{out_file.stem}"
    if r.returncode != 0:
      raise Failure(f"{name} failed:\n{r.stdout}\n{r.stderr}")
    check_output(name, r.stdout, out_file, out_file.with_suffix(".re"),
                 bless)
    print(f"ok   {name}")


def python_suite(env, bless, required):
  have = subprocess.run([sys.executable, "-c", "import muninn_db"], env=env,
                        capture_output=True).returncode == 0
  if not have:
    if required:
      raise Failure("python: muninn_db cannot be imported")
    print("skip python/ (muninn_db is not installed)")
    return
  for script in sorted((SAMPLES / "python").glob("*.py")):
    with tempfile.TemporaryDirectory() as tmp:
      r = subprocess.run([sys.executable, str(script)], cwd=tmp, env=env,
                         capture_output=True, text=True, timeout=300)
    name = f"python/{script.name}"
    if r.returncode != 0:
      raise Failure(f"{name} failed:\n{r.stdout}\n{r.stderr}")
    check_output(name, r.stdout, script.with_suffix(".out"),
                 script.with_suffix(".re"), bless)
    print(f"ok   {name}")


def help_suite(env, bless):
  """cli-help/<command>.txt equals `muninn <command> --help`."""
  for f in sorted((SAMPLES / "cli-help").glob("*.txt")):
    args = ["muninn"] + ([] if f.stem == "muninn" else f.stem.split(".")) \
      + ["--help"]
    actual = run_shell(" ".join(args), ROOT, env)
    name = f"cli-help/{f.name}"
    if bless:
      f.write_text(actual)
    elif actual != f.read_text():
      raise Failure(f"{name} differs from `{' '.join(args)}`; rerun with "
                    "--bless to update it")
    print(f"ok   {name}")


def markdown_blocks(path, heading):
  """The ```sh blocks in the section of `path` under `heading`."""
  text = path.read_text()
  start = text.index("\n" + heading + "\n")
  level = heading.split(" ")[0]
  end = len(text)
  for m in re.finditer(r"\n(#+) ", text[start + 1:]):
    if len(m.group(1)) <= len(level):
      end = start + 1 + m.start()
      break
  return re.findall(r"```sh\n(.*?)```", text[start:end], re.S)


def markdown_suite(name, sections, env, fixture_files):
  """Runs the shell blocks of markdown sections in order; a line
  `muninn serve ... &` starts the server. Every output must be JSON
  without an "error" key."""
  with tempfile.TemporaryDirectory() as tmp:
    work = pathlib.Path(tmp)
    for src in fixture_files:
      shutil.copy(src, work / src.name)
    server = None
    try:
      for path, heading in sections:
        for block in markdown_blocks(ROOT / path, heading):
          lines = []
          for line in block.splitlines():
            if re.match(r"^muninn serve .*&\s*$", line):
              server = Server(line, work, env)
            else:
              lines.append(line)
          if server is None:
            raise Failure(f"{path} {heading}: no `muninn serve ... &` line")
          out = run_shell(server.substitute("\n".join(lines)), work, env)
          values = json_values(out)
          if not values or any(isinstance(v, dict) and "error" in v
                               for v in values):
            raise Failure(f"{path} {heading}: unexpected output:\n{out}")
        print(f"ok   {name}: {path} {heading}")
    finally:
      if server:
        server.stop()


def main():
  ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  ap.add_argument("--bin", required=True, type=pathlib.Path)
  ap.add_argument("--bless", action="store_true")
  ap.add_argument("--require-python", action="store_true")
  ap.add_argument("suites", nargs="*")
  a = ap.parse_args()
  bin_dir = a.bin.resolve()
  if not (bin_dir / ("muninn" + EXE)).exists():
    sys.exit(f"{bin_dir}/muninn not found; build it first "
             "(cargo build -p muninn-server)")
  env = dict(os.environ)
  env["PATH"] = str(bin_dir) + os.pathsep + env["PATH"]
  env.pop("MUNINN_API_KEY", None)
  suites = {
    "http": lambda: shell_suite("http", env, a.bless),
    "security": lambda: shell_suite("security", env, a.bless),
    "access": lambda: shell_suite("access", env, a.bless),
    "cli": lambda: shell_suite("cli", env, a.bless),
    "ops": lambda: shell_suite("ops", env, a.bless),
    "mcp": lambda: shell_suite("mcp", env, a.bless),
    "filters": lambda: filters_suite(env, a.bless),
    "rust": lambda: rust_suite(bin_dir, env, a.bless),
    "python": lambda: python_suite(env, a.bless, a.require_python),
    "cli-help": lambda: help_suite(env, a.bless),
    "readme": lambda: markdown_suite(
      "readme", [("README.md", "### Server")], env, []),
    "api": lambda: markdown_suite(
      "api", [("docs/API.md", "## Example"),
              ("docs/API.md",
               "### Bulk import: `POST /v1/collections/{name}/"
               "documents:bulk[?batch=N]`")],
      env, [SAMPLES / "api" / "docs.jsonl"]),
  }
  chosen = a.suites or list(suites)
  failed = []
  for s in chosen:
    try:
      suites[s]()
    except Failure as e:
      print(f"FAIL {s}: {e}")
      failed.append(s)
  if failed:
    sys.exit(f"{len(failed)} suite(s) failed: {', '.join(failed)}")
  print(f"all {len(chosen)} suites passed")


if __name__ == "__main__":
  main()
