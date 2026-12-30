# syntax=docker/dockerfile:1

# ── Stage 1: Build ──────────────────────────────────────────────────────────
# Keep this on the same Debian release as the runtime image, so glibc matches.
FROM rust:1.94-slim-bookworm AS builder
WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends pkg-config libssl-dev \
    && rm -rf /var/lib/apt/lists/*

# .dockerignore limits this to the manifests, the axon-* crates and config.
COPY . .

# The cache mounts keep dependencies compiled between builds.
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/app/target \
    cargo build --release --locked -p axon-server \
    && cp target/release/axon-server /axon-server

# ── Stage 2: Runtime ─────────────────────────────────────────────────────────
FROM gcr.io/distroless/cc-debian12
WORKDIR /
COPY --from=builder /axon-server /axon-server
COPY config /config
EXPOSE 3000
ENTRYPOINT ["/axon-server"]
