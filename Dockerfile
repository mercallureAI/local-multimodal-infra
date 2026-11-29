# The controller and the CPU worker, built with Nix from flake.nix
# (.#rootfs-cpu): the image holds that root file system and its Nix
# closure, nothing else (no distribution, no shell or package manager). Every
# input is pinned by flake.lock, Cargo.lock and the ONNX Runtime NuGet
# digests in flake.nix.
FROM nixos/nix:2.35.6@sha256:b49cb33f3a7e5cf3933ad8774529de0e3807ec5cf54987aa7ccdfb49f2fc55ed AS builder

# Extra binary caches (space-separated URLs), e.g. a closer mirror of
# cache.nixos.org. CUDA and cuDNN are unfree: cache.nixos-cuda.org has them.
ARG NIX_SUBSTITUTERS=""
RUN printf '%s\n' \
        'experimental-features = nix-command flakes' \
        'max-jobs = auto' \
        "extra-substituters = ${NIX_SUBSTITUTERS} https://cache.nixos-cuda.org" \
        'extra-trusted-public-keys = cache.nixos-cuda.org:74DUi4Ye579gUqzH4ziL9IyiJBlDpMRn9MBN8oNan9M=' \
        >> /etc/nix/nix.conf

# One layer per input, so a code change neither downloads nixpkgs, ONNX
# Runtime and CUDA nor the crates again.
WORKDIR /src
COPY flake.nix flake.lock ./
RUN nix build --no-link path:/src#onnxruntime-cpu
COPY Cargo.toml Cargo.lock ./
RUN nix build --no-link path:/src#cargo-deps
COPY crates crates
COPY configs configs
RUN set -eux; \
    nix build -o /rootfs path:/src#rootfs-cpu; \
    mkdir -p /out/nix/store /out/tmp; \
    chmod 1777 /out/tmp; \
    cp -a $(nix-store -qR /rootfs) /out/nix/store/; \
    cp -a /rootfs/. /out/

FROM scratch
COPY --from=builder /out/ /
WORKDIR /app
ENV ORT_DYLIB_PATH=/usr/local/lib/libonnxruntime.so \
    SSL_CERT_FILE=/etc/ssl/certs/ca-bundle.crt \
    RUST_LOG=info
