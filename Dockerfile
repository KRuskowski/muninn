# syntax=docker/dockerfile:1
#
# The muninn server: the `muninn` binary on a distroless base (glibc,
# libstdc++ and CA certificates, no shell), as a non-root user, data in
# the /data volume, with the ONNX Runtime library its embedding models
# run on (Microsoft's release, pinned in scripts/onnxruntime.pins) in
# /usr/local/lib. Usage and settings: docs/DOCKER.md.
#
# The binary comes from one of two stages, chosen with --build-arg BINARY:
#   source    (default) compile it from this checkout:
#               docker build -t muninn .
#   prebuilt  copy release binaries from dist/docker/<arch>/muninn (arch
#             amd64 or arm64), as the release workflow does, so that a
#             multi-platform image needs no emulation:
#               docker buildx build --build-arg BINARY=prebuilt \
#                 --platform linux/amd64,linux/arm64 .

ARG BINARY=source

FROM rust:1.100.1-bookworm AS source
WORKDIR /src
COPY . .
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/src/target \
    cargo build --release --locked -p muninn-server --bin muninn \
 && install -D target/release/muninn /out/muninn
# ONNX Runtime for this architecture, checked against its pinned SHA-256.
ARG TARGETARCH
RUN set -eu; \
    case "$TARGETARCH" in \
      amd64) p=linux-x64 ;; arm64) p=linux-aarch64 ;; \
      *) echo "no ONNX Runtime for $TARGETARCH" >&2; exit 1 ;; \
    esac; \
    set -- $(awk -v p="$p" '$1 == p { print $2, $3, $4 }' \
      scripts/onnxruntime.pins); \
    v=$1 sha=$2 url=$3; \
    curl -fsSL -o /tmp/ort.tgz "$url"; \
    echo "$sha  /tmp/ort.tgz" | sha256sum -c -; \
    tar -xzf /tmp/ort.tgz -C /tmp; \
    d=/tmp/onnxruntime-$p-$v; \
    cp "$d/lib/libonnxruntime.so.$v" /out/libonnxruntime.so; \
    cp "$d/LICENSE" /out/ONNXRUNTIME-LICENSE.txt; \
    cp "$d/ThirdPartyNotices.txt" /out/ONNXRUNTIME-ThirdPartyNotices.txt

FROM scratch AS prebuilt
ARG TARGETARCH
COPY dist/docker/${TARGETARCH}/ /out/

FROM ${BINARY} AS binary

# An empty /data for the volume and /models for embedding models, owned
# by the runtime user (distroless has no shell to create them).
FROM scratch AS datadir
WORKDIR /data
WORKDIR /models

# Pinned by digest (Dependabot updates it); tag cc-debian13:nonroot.
FROM gcr.io/distroless/cc-debian13:nonroot@sha256:147226966a55b5d45e282d5c504872f2b0abcc2ef2a3a7eba44f8e175f872bdd
COPY --from=binary --chmod=0755 /out/muninn /usr/local/bin/muninn
# muninn finds the library in ../lib beside its binary.
COPY --from=binary /out/libonnxruntime.so /usr/local/lib/libonnxruntime.so
COPY --from=binary /out/ONNXRUNTIME-LICENSE.txt /out/ONNXRUNTIME-ThirdPartyNotices.txt /usr/share/doc/onnxruntime/
COPY --from=datadir --chown=65532:65532 /data /data
COPY --from=datadir --chown=65532:65532 /models /models
# Where collections find their embedding models (`muninn model fetch`
# downloads into it); mount a volume there to keep them.
ENV MUNINN_MODELS=/models
USER 65532:65532
VOLUME /data
EXPOSE 7700
ENTRYPOINT ["/usr/local/bin/muninn"]
CMD ["serve", "--data", "/data", "--addr", "0.0.0.0:7700"]
