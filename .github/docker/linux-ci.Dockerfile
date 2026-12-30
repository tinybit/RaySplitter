# Pre-baked Linux CI image for RaySplitter (Ubuntu 24.04 + toolchain + SDL3/Catch2/GLM/JSON/ImGui).
# Rebuilt only when this Dockerfile or cmake/deps* changes; eliminates apt-get and SDL3 probes in CI.
FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ca-certificates \
    cmake \
    curl \
    git \
    ninja-build \
    pkg-config \
    libx11-dev \
    libxext-dev \
    libxrandr-dev \
    libxcursor-dev \
    libxi-dev \
    libxfixes-dev \
    libxss-dev \
    libxtst-dev \
    libwayland-dev \
    libxkbcommon-dev \
    libegl-dev \
    libgl1-mesa-dev \
    libdbus-1-dev \
    && rm -rf /var/lib/apt/lists/*

# Install sccache for fast incremental C++ object caching across CI runs
ARG SCCACHE_VERSION=v0.23.0
RUN arch=$(uname -m) && \
    curl -fsSL "https://github.com/mozilla/sccache/releases/download/${SCCACHE_VERSION}/sccache-${SCCACHE_VERSION}-${arch}-unknown-linux-musl.tar.gz" \
    | tar -xz --strip-components=1 -C /usr/local/bin "sccache-${SCCACHE_VERSION}-${arch}-unknown-linux-musl/sccache" && \
    chmod +x /usr/local/bin/sccache

# Build and install pinned RaySplitter third-party dependencies into /opt/raysplitter-deps
COPY cmake/deps_versions.cmake /tmp/rs-cmake/deps_versions.cmake
COPY cmake/deps/CMakeLists.txt /tmp/rs-cmake/deps/CMakeLists.txt

RUN cmake -S /tmp/rs-cmake/deps -B /tmp/rs-deps-build -G Ninja \
        -DCMAKE_BUILD_TYPE=Debug \
        -DCMAKE_INSTALL_PREFIX=/opt/raysplitter-deps && \
    cmake --build /tmp/rs-deps-build --parallel && \
    rm -rf /tmp/rs-cmake /tmp/rs-deps-build

ENV RS_DEPS_PREFIX=/opt/raysplitter-deps
