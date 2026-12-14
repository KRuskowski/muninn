# syntax=docker/dockerfile:1
#
# The muninn server: the `muninn` binary on a distroless base (glibc and
# CA certificates, no shell), as a non-root user, data in the /data
# volume. Usage and settings: docs/DOCKER.md.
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

FROM scratch AS prebuilt
ARG TARGETARCH
COPY dist/docker/${TARGETARCH}/muninn /out/muninn

FROM ${BINARY} AS binary

# An empty /data for the volume and /models for embedding models, owned
# by the runtime user (distroless has no shell to create them).
FROM scratch AS datadir
WORKDIR /data
WORKDIR /models

# Pinned by digest (Dependabot updates it); tag cc-debian13:nonroot.
FROM gcr.io/distroless/cc-debian13:nonroot@sha256:29ee70762214fe8190cea04ef1c0a84a8365879e047ce8f911ae5a5ab2355fa2
COPY --from=binary --chmod=0755 /out/muninn /usr/local/bin/muninn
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
