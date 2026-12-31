#!/usr/bin/env bash
set -euo pipefail

export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-4}"

python3 scripts/check_licenses.py
python3 scripts/check_opt_in_isolation.py
python3 scripts/check_budgets.py
python3 scripts/test_ci_gates.py
