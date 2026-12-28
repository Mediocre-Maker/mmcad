# Multi-stage minimal headless mmcad HTTP microservice (~2 MB final scratch image)
FROM rust:1.83-alpine AS builder
RUN apk add --no-cache musl-dev
WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY crates ./crates
RUN RUSTFLAGS="--remap-path-prefix=/root=/home -C target-feature=+crt-static" \
    cargo build --release -p mmcad-server -p mmcad-cli && \
    strip target/release/mmcad-server target/release/mmcad

FROM scratch
COPY --from=builder /src/target/release/mmcad-server /mmcad-server
COPY --from=builder /src/target/release/mmcad /mmcad
ENV MMCAD_BIND=0.0.0.0:8080
EXPOSE 8080
ENTRYPOINT ["/mmcad-server"]
