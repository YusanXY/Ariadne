#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../env/static-best.env"
RUN_ID="${GLM52_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"
RUN_ROOT="${GLM52_RUN_ROOT:-$ROOT/.runtime/ariadne_glm52_runs}"
export RUN_DIR="$RUN_ROOT/static-m16-nsys-$RUN_ID"
export PROFILE_STEPS=100
export PROFILE_START_STEP=after_last_first_token
[[ ! -e "$RUN_DIR" ]] || { echo "Refusing to overwrite $RUN_DIR" >&2; exit 2; }
cd "$REPO"
exec bash scripts/glm52_decode/run_decode_nsys.sh static_only_m16_graph16_deepep_ll_100step
