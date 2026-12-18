#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause
# Build a private scoped wheel. A filtered SEL never touches the checkout.
set -euo pipefail
keys=all
out=
jobs=20
while (($#)); do
    case "$1" in
        --keys) keys=$2; shift 2 ;;
        --keys=*) keys=${1#*=}; shift ;;
        --out) out=$2; shift 2 ;;
        -j) jobs=$2; shift 2 ;;
        *) echo "usage: $0 --out NEW_DIRECTORY [--keys 0,7,13,16|all] [-j N]" >&2; exit 2 ;;
    esac
done
op=flash_kda_cp_fwd
root=$(cd "$(dirname "$0")/../../../../.." && pwd)
[[ -n "$out" && "$jobs" =~ ^[1-9][0-9]*$ ]]
mkdir "$out"
out=$(cd "$out" && pwd)
[[ "$out/" != "$root/"* ]] || { echo "use an output directory outside the checkout" >&2; exit 2; }
mkdir "$out"/{source,tmp}
export TMPDIR="$out/tmp" FLA_NPU_SOC=ascend950
tar -C "$root" --exclude=./.git --exclude=./build --exclude=./build_out --exclude=./third_party -cf - . |
    tar -C "$out/source" -xf -
cd "$out/source"
cp -a "$(realpath "$root/third_party")" third_party
python3 - "$keys" <<'PY'
import re
import sys
from pathlib import Path

header = Path("fla/ops/ascendc/cp/flash_kda_cp_fwd/op_kernel/flash_kda_cp_fwd_tiling_key.h")
source = header.read_text()
rows = re.findall(r"^#define (KCP_FWD_KEY_\w+) (\d+)$", source, re.M)
assert [int(i) for _, i in rows] == list(range(24))
arg = sys.argv[1].strip("{}")
ids = list(range(24)) if arg in ("all", "0..23") else sorted(map(int, arg.split(",")))
if len(ids) != len(set(ids)) or not set(ids) <= set(range(24)):
    raise ValueError("expected unique logical IDs 0..23")
if len(ids) < 24:
    selected = ",\n            ".join(rows[i][0] for i in ids)
    prefix, suffix = source.split("ASCENDC_TPL_SEL(")
    start, end = suffix.split("ASCENDC_TPL_UI_LIST,")
    header.write_text(prefix + "ASCENDC_TPL_SEL(" + start + "ASCENDC_TPL_UI_LIST,\n            " +
                      selected + ")));" + end.split(")));", 1)[1])
Path("../keys").write_text(",".join(map(str, ids)) + "\n")
PY
exec python3 scripts/build_wheel.py --no-progress --wheel-dir "$out/dist" \
    --build-args="--ops=$op --soc=ascend950 -j$jobs"
