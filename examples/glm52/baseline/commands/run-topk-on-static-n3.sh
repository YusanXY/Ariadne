#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../env/topk-on-static.env"
RUN_ID="${GLM52_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"
RUN_ROOT="${GLM52_RUN_ROOT:-$ROOT/.runtime/ariadne_glm52_runs}"
export SAMPLES=3
export SAMPLE_ROOT="$RUN_ROOT/static-topk-m16-n3-$RUN_ID"
[[ ! -e "$SAMPLE_ROOT" ]] || { echo "Refusing to overwrite $SAMPLE_ROOT" >&2; exit 2; }
cd "$REPO"
exec bash scripts/glm52_decode/run_decode_restart_samples.sh
