#!/usr/bin/env bash
set -euo pipefail
# Compatibility entry point. All stage selection lives in Model_Preparation.sh.
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/Model_Preparation.sh" --until cv "$@"
