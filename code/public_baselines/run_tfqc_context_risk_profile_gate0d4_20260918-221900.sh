#!/usr/bin/env bash
set -euo pipefail

export TFQC_CONTEXT_RISK_RUN_ID="gate0d4_20260918-221900"
export TFQC_CONTEXT_RISK_RUN_LABEL="Gate-0D4"
export TFQC_CONTEXT_RISK_PHYSICAL_GPU="4"
exec "$(dirname "$0")/run_tfqc_context_risk_profile_gate0d1_20260918-211255.sh" "$@"
