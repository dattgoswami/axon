# ── Stage 1: Build ──────────────────────────────────────────────────────────
FROM rust:1.78-slim AS builder
WORKDIR /app

# Cache dependency compilation separately from source.
COPY Cargo.toml Cargo.lock ./
COPY axon-core/Cargo.toml   axon-core/
COPY axon-batch/Cargo.toml  axon-batch/
COPY axon-worker/Cargo.toml axon-worker/
COPY axon-cache/Cargo.toml  axon-cache/
COPY axon-macros/Cargo.toml axon-macros/
COPY axon-server/Cargo.toml axon-server/

# Create stub src files so cargo can resolve the workspace without full sources.
RUN for crate in axon-core axon-batch axon-worker axon-cache axon-server; do \
      mkdir -p $crate/src && echo "fn main() {}" > $crate/src/main.rs; \
    done && \
    mkdir -p axon-macros/src && echo "" > axon-macros/src/lib.rs

RUN cargo build --release -p axon-server 2>/dev/null; true

# Now copy real sources and rebuild (only changed crates recompile).
COPY axon-core/src   axon-core/src/
COPY axon-batch/src  axon-batch/src/
COPY axon-worker/src axon-worker/src/
COPY axon-cache/src  axon-cache/src/
COPY axon-macros/src axon-macros/src/
COPY axon-server/src axon-server/src/
COPY config          config/

RUN cargo build --release -p axon-server

# ── Stage 2: Runtime ─────────────────────────────────────────────────────────
FROM gcr.io/distroless/cc-debian12
WORKDIR /
COPY --from=builder /app/target/release/axon-server /axon-server
COPY --from=builder /app/config /config
EXPOSE 3000
ENTRYPOINT ["/axon-server"]
