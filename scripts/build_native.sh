#!/usr/bin/env bash
# Build the freestanding zero-libc C23 library `libplatonic_core.{a,so}` from
# Lean 4.36.0's generated C IR (`PlatonicCore/Transport/TransportTypes.c`) and
# the thin C23 ABI shim (`abi/platonic_hott.c`).
#
# Follows the /home/dt/src/witt3rd/vbm freestanding native pattern:
#   - Compiles with clang -ffreestanding -nostdlib -nostdlibinc (stub headers from VBM_RT_INC)
#   - Links with ld.lld -r --gc-sections keeping ONLY the public platonic_hott_* ABI symbols
#   - Verifies `nm -u` is EMPTY on both platonic_core.o and libplatonic_core.so
#
# Usage: scripts/build_native.sh [OUTDIR] [--no-so]
set -euo pipefail

here=$(cd "$(dirname "$0")/.." && pwd)
cd "$here"

out=${1:-"$here/.build/native"}
mkdir -p "$out"

vbm_rt_inc=${VBM_RT_INC:-"$HOME/src/witt3rd/vbm/lib/vbm-json/runtime/include"}
if [ ! -d "$vbm_rt_inc" ]; then
  echo "build_native: VBM freestanding header dir not found: $vbm_rt_inc" >&2
  echo "  Set VBM_RT_INC to the runtime/include directory from witt3rd/vbm." >&2
  exit 1
fi

ir_c=".lake/build/ir/PlatonicCore/Transport/TransportTypes.c"
ir_b8_c=".lake/build/ir/PlatonicCore/Transport/SignedPermTypes.c"
if [ ! -f "$ir_c" ] || [ ! -f "$ir_b8_c" ]; then
  lake build PlatonicCore >/dev/null
fi
[ -f "$ir_c" ] || { echo "build_native: $ir_c missing after lake build" >&2; exit 1; }
[ -f "$ir_b8_c" ] || { echo "build_native: $ir_b8_c missing after lake build" >&2; exit 1; }

tc=$(dirname "$(dirname "$(readlink -f "$(command -v lean)")")")
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

arch=()
[ "$(uname -m)" != aarch64 ] || arch=(-mno-outline-atomics)

cf_lean=(
  -ffreestanding -nostdlib -nostdlibinc
  -fno-stack-protector -fno-builtin
  -ffunction-sections -fdata-sections
  -O2 -fPIC -DNDEBUG
  "${arch[@]}"
  -I"$vbm_rt_inc" -I"$tc/include"
)

cf_abi=(
  -std=c23 -ffreestanding -nostdlib -nostdinc
  -fno-stack-protector -fno-builtin
  -ffunction-sections -fdata-sections
  -O2 -fPIC -DNDEBUG
  -Wall -Wextra -Werror
  "${arch[@]}"
  -I"$here/include" -I"$vbm_rt_inc"
)

clang "${cf_lean[@]}" -c "$ir_c" -o "$tmp/transport_types.o"
clang "${cf_lean[@]}" -c "$ir_b8_c" -o "$tmp/signed_perm_types.o"
clang "${cf_abi[@]}" -c "$here/abi/platonic_hott.c" -o "$tmp/abi.o"

keep=(
  platonic_hott_c4_inv_pose
  platonic_hott_c4_compose_pose
  platonic_hott_c4_act_x
  platonic_hott_c4_act_y
  platonic_hott_c4_dot2
  platonic_hott_c4_transport_probe_eval
  platonic_hott_c4_materialize_view
  platonic_hott_c4_transport_probe_batch
  platonic_hott_b8_id_pose
  platonic_hott_b8_valid_pose
  platonic_hott_b8_src_lane
  platonic_hott_b8_neg_bit
  platonic_hott_b8_inv_pose
  platonic_hott_b8_compose_pose
  platonic_hott_b8_act_vec8
  platonic_hott_b8_dot8
  platonic_hott_b8_materialize_view
  platonic_hott_b8_transport_probe_batch
)

und_args=()
for k in "${keep[@]}"; do
  und_args+=(--undefined="$k")
done

ld.lld -r --gc-sections "${und_args[@]}" -o "$tmp/all.o" \
  "$tmp/transport_types.o" "$tmp/signed_perm_types.o" "$tmp/abi.o"
printf '%s\n' "${keep[@]}" > "$tmp/keep.txt"
objcopy --keep-global-symbols="$tmp/keep.txt" "$tmp/all.o" "$out/platonic_core.o"

rm -f "$out/libplatonic_core.a"
llvm-ar rcs "$out/libplatonic_core.a" "$out/platonic_core.o"

und=$(nm -u "$out/platonic_core.o" | sed 's/^ *U //')
if [ -n "$und" ]; then
  echo "build_native: platonic_core.o has undefined symbols (libc/runtime leak): $und" >&2
  exit 1
fi

if [ "${2:-}" != "--no-so" ]; then
  ld.lld -shared -z noexecstack --gc-sections --no-undefined -o "$out/libplatonic_core.so" "$out/platonic_core.o"
  und_so=$(nm -D -u "$out/libplatonic_core.so" | sed 's/^ *U //')
  if [ -n "$und_so" ]; then
    echo "build_native: libplatonic_core.so imports symbols (libc leak): $und_so" >&2
    exit 1
  fi
fi

echo "build_native: $out"
echo "  platonic_core.o    : $(stat -c %s "$out/platonic_core.o") bytes (nm -u: none)"
echo "  libplatonic_core.a : $(stat -c %s "$out/libplatonic_core.a") bytes"
[ -f "$out/libplatonic_core.so" ] && echo "  libplatonic_core.so: $(stat -c %s "$out/libplatonic_core.so") bytes (nm -D -u: none)"
