#!/usr/bin/env bash
# Rebuild everything: warehouse tables and data tests, then models, then Python tests.
set -euo pipefail
cd "$(dirname "$0")"
export DBT_SEND_ANONYMOUS_USAGE_STATS=false
mkdir -p build
dbt build --project-dir dbt --profiles-dir dbt
python src/train.py
python -m pytest -q tests
