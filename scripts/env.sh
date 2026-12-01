#!/bin/sh
# Log the machine and compiler, and refuse to produce benchmark numbers unless
# this is arm64 with Apple clang. `make bench` runs this first and stops if it
# fails, so a results table can never come from the wrong machine/toolchain.
set -u
out=results/env.txt
mkdir -p results
{
  echo "\$ uname -m";                          uname -m
  echo "\$ clang --version";                   clang --version
  echo "\$ sysctl -n machdep.cpu.brand_string"; sysctl -n machdep.cpu.brand_string
  echo "\$ sysctl hw.optional.arm.FEAT_SME";   sysctl hw.optional.arm.FEAT_SME
} > "$out" 2>&1
cat "$out"

if [ "$(uname -m)" != "arm64" ]; then
  echo "REFUSING: not arm64, no numbers will be reported." >&2; exit 1
fi
if ! clang --version 2>/dev/null | head -1 | grep -q '^Apple clang'; then
  echo "REFUSING: clang is not Apple clang, no numbers will be reported." >&2; exit 1
fi
echo "environment OK (arm64, Apple clang)"
