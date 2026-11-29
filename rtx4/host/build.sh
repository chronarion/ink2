#!/bin/bash
# Builds the CPU emulation of moe4i.cu (cuda_host.h): the kernel source itself, every CUDA thread a fiber, for checks
# against ref4.py without a GPU. IEEE fp32: no FMA contraction, no fast math.
#   host/build.sh [OUT_DIR=host/build] [VARIANT ...=exact fast exact_fpp8]
set -e
cd "$(dirname "${BASH_SOURCE[0]}")/.."
OUT=${1:-host/build}; shift || true
mkdir -p "$OUT"
CXX="g++ -O2 -std=c++17 -ffp-contract=off -fno-fast-math -fno-strict-aliasing -Wall -Wno-unknown-pragmas -Wno-unused-function -DMOE4I_HOST -shared -fPIC -I. -x c++ moe4i.cu"
for v in ${@:-exact fast exact_fpp8}; do
  case $v in exact) f="" ;; fast) f="-DMOE4I_FAST" ;; fasti) f="-DMOE4I_FASTI" ;; exact_fpp8) f="-DMOE4I_FPP=8" ;; strict) f="-DMOE4I_X_FMA_COLS=0 -DMOE4I_ACT_FMA_COLS=0" ;; *) echo "unknown variant $v"; exit 2 ;; esac
  $CXX $f -o "$OUT/libmoe4i_$v.so"
done
ls -la "$OUT"
