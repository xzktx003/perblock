#!/usr/bin/env bash
set -euo pipefail

export TFQC_CONTEXT_RISK_RUN_ID="gate0d2_20260918-214456"
exec "$(dirname "$0")/run_tfqc_context_risk_profile_gate0d1_20260918-211255.sh" "$@"
