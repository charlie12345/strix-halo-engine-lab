#!/usr/bin/env bash
# Compile-only SASS guard (no GPU): a memory descriptor is a 64-bit uniform register pair, so its index must be even. An odd
# desc[URn] is an encoding ptxas should never emit; the r16 narrow MoE form hit one (L2 cache-hinted 8-byte cp.async with a
# uniform shared offset, sm_120, CUDA 13.0) and the first launch faulted with "illegal instruction".
# Usage: sass_desc_guard.sh <binary-or-cubin> [cuobjdump]   exit 0 = clean, 1 = odd descriptor found, 2 = usage / tool error
set -euo pipefail
bin=${1:?usage: sass_desc_guard.sh <binary-or-cubin> [cuobjdump]}
tool=${2:-cuobjdump}
sass=$("$tool" -sass "$bin") || { echo "sass_desc_guard: $tool failed on $bin" >&2; exit 2; }
hits=$(printf '%s\n' "$sass" | awk '/Function :/ {fn = $NF} /desc\[UR[0-9]*[13579]\]/ {n++; if (n <= 5) print fn ": " $0} END {print "odd-desc " n + 0}')
count=$(printf '%s\n' "$hits" | tail -n 1 | awk '{print $2}')
printf '%s\n' "$hits" | sed 's/  */ /g'
if [ "$count" != "0" ]; then echo "sass_desc_guard: FAIL ($count odd descriptor operands)"; exit 1; fi
echo "sass_desc_guard: PASS"
