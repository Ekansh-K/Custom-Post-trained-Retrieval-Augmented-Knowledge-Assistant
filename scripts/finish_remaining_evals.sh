#!/usr/bin/env bash
# After run_next_gpu.sh exits: S3 and S4-eos fair evals, then ALL_EVALS_DONE.
set -euo pipefail
cd /home/ubuntu/TA_Project
# shellcheck disable=SC1091
source /home/ubuntu/venvs/ta/bin/activate
export PYTHONPATH=src
export PYTHONUNBUFFERED=1

WAIT_PID="${1:-}"
LOG=artifacts/next_gpu.log
ts() { date -u +%FT%TZ; }
log() { echo "$(ts) $*"; }

if [[ -n "$WAIT_PID" ]]; then
  log "wait for pid $WAIT_PID"
  while kill -0 "$WAIT_PID" 2>/dev/null; do
    sleep 20
  done
  log "pid $WAIT_PID exited"
fi

if [[ ! -f artifacts/rft_fair_preds_hybrid.jsonl ]]; then
  log "missing rft fair preds; not starting leftover evals"
  echo "FAILED_MISSING_RFT"
  exit 1
fi

if [[ ! -f artifacts/compare_s1_rft.json && -f artifacts/s1_fair_preds_hybrid.jsonl ]]; then
  python scripts/compare_preds.py \
    --a artifacts/s1_fair_preds_hybrid.jsonl \
    --b artifacts/rft_fair_preds_hybrid.jsonl \
    --out artifacts/compare_s1_rft.json || true
fi

if [[ -f artifacts/s3_raft/adapter_config.json && ! -f artifacts/s3_fair_preds_hybrid.jsonl ]]; then
  log "fair eval S3 RAG+256"
  python scripts/eval_fair.py --adapter artifacts/s3_raft --tag s3_fair
  python scripts/compare_preds.py \
    --a artifacts/s1_fair_preds_hybrid.jsonl \
    --b artifacts/s3_fair_preds_hybrid.jsonl \
    --out artifacts/compare_s1_s3.json
else
  log "skip S3 fair"
fi

if [[ -f artifacts/s4_eos/adapter_config.json && ! -f artifacts/s4_eos_fair_preds_hybrid.jsonl ]]; then
  log "fair eval S4-eos RAG+256"
  python scripts/eval_fair.py --adapter artifacts/s4_eos --tag s4_eos_fair
  python scripts/compare_preds.py \
    --a artifacts/s1_fair_preds_hybrid.jsonl \
    --b artifacts/s4_eos_fair_preds_hybrid.jsonl \
    --out artifacts/compare_s1_s4_eos.json
else
  log "skip S4-eos fair"
fi

log "all remaining evals finished"
echo ALL_EVALS_DONE
