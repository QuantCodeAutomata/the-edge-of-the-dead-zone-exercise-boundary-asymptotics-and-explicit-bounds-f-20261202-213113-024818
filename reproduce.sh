#!/usr/bin/env bash
# Runs the test suite and every experiment of the replication, from the
# repository root, writing aggregate metrics and plots to results/.
set -uo pipefail
cd "$(dirname "$0")"

python -m pytest -q
for exp in exp1 exp2 exp3 exp4 exp5 exp6; do
    echo "=== python -m exp.${exp} ==="
    python -m "exp.${exp}"
done
