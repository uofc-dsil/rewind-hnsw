#!/usr/bin/env bash
# Quick start for Rewind-HNSW: configures a Debug build in build/, compiles the sanity tests, and runs
# them offline. Exits 0 only when all tests pass.
#
#     ./quickstart.sh
#
# Requires CMake 3.18 or newer, Make, a C++20 compiler, and CTest on PATH.

set -euo pipefail

# Run from the repository root so relative paths below resolve cleanly.
repository_dir="$(dirname "${BASH_SOURCE[0]}")"
cd "$repository_dir"

# Step 1. Configure the build in build/.
# - HNSW_MAX_VERSIONS=8 sets the default capacity for targets without a fixed capacity (sanity
#   tests override this per target).
# - Debug keeps assertions enabled for checkIntegrity(), and -O1 overrides the -Ofast default in
#   CMakeLists.txt so debug builds stay fast and debuggable.
# - HNSW_SMOKE_TESTS=OFF clears any cached smoke-test option in build/ (smoke tests need numpy).
cmake -S . -B build -G "Unix Makefiles" \
    -DHNSW_MAX_VERSIONS=8 \
    -DCMAKE_BUILD_TYPE=Debug \
    -DCMAKE_CXX_FLAGS_DEBUG=-O1 \
    -DHNSW_SMOKE_TESTS=OFF

# Step 2. Build the test runner and all sanity test binaries.
make -C build main -j2

# Step 3. Run the sanity tests from build/, where CTest looks for its test definitions.
cd build
./main --sanity
