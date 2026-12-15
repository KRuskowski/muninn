#!/usr/bin/env bash
# Smoke test of a muninn Docker image.
#
# usage: scripts/docker-smoke.sh IMAGE VERSION [PLATFORM]
#
# Checks that the image's default command refuses to start without an
# API key, then starts it with an API key and an extra allowed host and
# checks: the reported version; that the API key and the Host check
# are enforced (also on /metrics); that backups over HTTP are off by
# default; that the non-root user can write to the
# /data volume and the data survives a restart; that `docker stop`
# shuts the server down cleanly; and that the image can embed text with
# the ONNX Runtime library it ships. PLATFORM (e.g. linux/arm64) runs a
# foreign image under emulation (QEMU binfmt), which is slow but works.
set -euo pipefail

[ $# -ge 2 ] || {
  echo "usage: scripts/docker-smoke.sh IMAGE VERSION [PLATFORM]" >&2
  exit 2
}
image=$1
version=$2
platform=(${3:+--platform "$3"})
name=muninn-smoke-$$
port=${SMOKE_PORT:-17700}
key=smoke-test-key
base=http://localhost:$port

fail() {
  echo "docker-smoke: FAIL: $*" >&2
  docker logs "$name" >&2 || true
  exit 1
}
cleanup() {
  docker rm -f "$name" >/dev/null 2>&1 || true
  docker volume rm -f "$name" >/dev/null 2>&1 || true
}
trap cleanup EXIT

# Status code of a request; extra arguments go to curl.
status() {
  curl -s -o /dev/null -w '%{http_code}' "$@"
}
wait_healthy() {
  for _ in $(seq 120); do
    [ "$(status "$base/v1/health")" = 200 ] && return 0
    sleep 0.5
  done
  fail "no answer on $base/v1/health"
}

user=$(docker image inspect -f '{{.Config.User}}' "$image")
case $user in
  "" | root | 0 | 0:*) fail "the image runs as root (User '$user')" ;;
esac

# Without an API key the default command (listening on 0.0.0.0) must
# refuse to start.
docker run --name "$name" "${platform[@]}" -v "$name:/data" "$image" \
  >/dev/null 2>&1 && fail "the server started without an API key"
logs=$(docker logs "$name" 2>&1)
grep -q 'refusing to listen on 0.0.0.0:7700 without an API key' <<<"$logs" ||
  fail "no clear error without an API key: $logs"
docker rm "$name" >/dev/null

docker run -d --name "$name" "${platform[@]}" -p "127.0.0.1:$port:7700" \
  -v "$name:/data" -e MUNINN_API_KEY=$key \
  -e MUNINN_ALLOWED_HOSTS=muninn.test "$image" >/dev/null
wait_healthy

health=$(curl -fsS "$base/v1/health")
echo "health: $health"
[ "$(jq -r .version <<<"$health")" = "$version" ] ||
  fail "version: want $version, got $health"

auth=(-H "Authorization: Bearer $key")
json=(-H 'Content-Type: application/json')
[ "$(status "$base/v1/collections")" = 401 ] ||
  fail "a request without the API key was not refused"
[ "$(status "${auth[@]}" "$base/v1/collections")" = 200 ] ||
  fail "a request with the API key was refused"
[ "$(status "${auth[@]}" -H 'Host: muninn.test' "$base/v1/collections")" \
  = 200 ] || fail "MUNINN_ALLOWED_HOSTS was not applied"
[ "$(status "${auth[@]}" -H 'Host: evil.test' "$base/v1/collections")" \
  = 403 ] || fail "a request for another host was not refused"

# Optional features are off by default: backups over HTTP need
# --backup-dir. Metrics are guarded like every endpoint.
[ "$(status "${auth[@]}" "${json[@]}" -X POST -d '{"path": "smoke"}' \
  "$base/v1/backup")" = 403 ] || fail "backups over HTTP are on by default"
[ "$(status "$base/metrics")" = 401 ] ||
  fail "/metrics answered without the API key"
metrics=$(curl -fsS "${auth[@]}" "$base/metrics")
grep -q '^# TYPE muninn_' <<<"$metrics" || fail "no muninn metrics: $metrics"

# Writes go to the volume as the non-root user and survive a restart.
[ "$(status "${auth[@]}" "${json[@]}" -X PUT \
  -d '{"text_fields": ["title"]}' "$base/v1/collections/smoke")" = 201 ] ||
  fail "cannot create a collection (is /data writable?)"
[ "$(status "${auth[@]}" "${json[@]}" -X POST \
  -d '{"documents": [{"id": 1, "text": {"title": "hello container"}}]}' \
  "$base/v1/collections/smoke/documents")" = 200 ] ||
  fail "cannot store a document"
docker restart -t 60 "$name" >/dev/null
wait_healthy
hits=$(curl -fsS "${auth[@]}" "${json[@]}" -X POST \
  -d '{"text": "hello", "k": 1}' "$base/v1/collections/smoke/search")
[ "$(jq -r '.hits[0].id' <<<"$hits")" = 1 ] ||
  fail "the document did not survive a restart: $hits"

docker stop -t 60 "$name" >/dev/null
code=$(docker inspect -f '{{.State.ExitCode}}' "$name")
[ "$code" = 0 ] || fail "exit code $code after docker stop"
logs=$(docker logs "$name" 2>&1)
grep -q 'database closed' <<<"$logs" ||
  fail "the server did not close the database on docker stop"
# The image embeds text with the ONNX Runtime it ships (the tiny test
# model from the repository, mounted read-only; nothing is downloaded).
tiny=$(cd "$(dirname "$0")/.." && pwd)/crates/muninn-embed/tests/data
out=$(docker run --rm "${platform[@]}" -v "$tiny:/tiny:ro" "$image" embed \
  --models /tiny --model tiny --pooling cls --max-tokens 64 "hello") ||
  fail "the image cannot embed: $out"
[ "$(jq -r .dim <<<"$out")" = 32 ] || fail "embedding: $out"
echo "docker-smoke: OK ($image${3:+, $3})"
