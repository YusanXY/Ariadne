#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 3 ]]; then
  echo "Usage: $0 <reference-n3-root> <candidate-n3-root> <output.json>" >&2
  exit 2
fi

REFERENCE_ROOT=$1
CANDIDATE_ROOT=$2
OUTPUT=$3
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../env/common.env"

args=()
for sample in 1 2 3; do
  reference="$REFERENCE_ROOT/sample_$sample/run_1.jsonl"
  candidate="$CANDIDATE_ROOT/sample_$sample/run_1.jsonl"
  [[ -f "$reference" ]] || { echo "Missing $reference" >&2; exit 2; }
  [[ -f "$candidate" ]] || { echo "Missing $candidate" >&2; exit 2; }
  args+=(--reference "$reference" --candidate "$candidate")
done

[[ ! -e "$OUTPUT" ]] || { echo "Refusing to overwrite $OUTPUT" >&2; exit 2; }
mkdir -p "$(dirname -- "$OUTPUT")"
exec "$RUNTIME/venv/bin/python" \
  "$REPO/scripts/glm52_decode/compare_decode_outputs.py" \
  "${args[@]}" \
  --expected-batch-size 128 \
  --require-exact \
  --output "$OUTPUT"
