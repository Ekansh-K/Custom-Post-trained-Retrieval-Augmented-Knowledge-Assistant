#!/usr/bin/env bash
# Dev-set work on the GPU box. Do not eval the 500-id test until a method wins on the 300.
set -euo pipefail
cd /home/ubuntu/TA_Project
# shellcheck disable=SC1091
source /home/ubuntu/venvs/ta/bin/activate
export PYTHONPATH=src
export PYTHONUNBUFFERED=1

mkdir -p artifacts data/rag_sft data/rft data/eval

ts() { date -u +%FT%TZ; }
log() { echo "$(ts) $*"; }
have() { [[ -f "$1" ]]; }

log "begin next-gpu host=$(hostname) gpu=$(nvidia-smi -L 2>/dev/null | head -1 || true)"

if ! have data/eval/test_ids.json; then
  log "build 500-id held-out test"
  python scripts/build_heldout_test.py
else
  log "skip held-out test (exists)"
fi

if ! have artifacts/retrieval_curve_dev.json; then
  log "hybrid Recall@k curve on 300-dev"
  python scripts/eval_retrieval_curve.py
else
  log "skip retrieval curve"
fi

if ! have artifacts/s1_fair_preds_hybrid.jsonl; then
  log "fair eval S1 RAG+256"
  python scripts/eval_fair.py --adapter artifacts/s1_sft --tag s1_fair
else
  log "skip S1 fair eval"
fi

if ! have data/rag_sft/hotpot_rag_sft.jsonl; then
  log "build RAG-context SFT jsonl (dev+test ids out)"
  python scripts/build_rag_sft_data.py
else
  log "skip RAG SFT data"
fi

if ! have artifacts/rag_sft/adapter_config.json; then
  log "train RAG-context SFT from s1_sft"
  python scripts/train_continue_sft.py --config configs/rag_sft.yaml
else
  log "skip RAG SFT train"
fi

if ! have artifacts/rag_sft_fair_preds_hybrid.jsonl; then
  log "fair eval rag_sft"
  python scripts/eval_fair.py --adapter artifacts/rag_sft --tag rag_sft_fair
  python scripts/compare_preds.py \
    --a artifacts/s1_fair_preds_hybrid.jsonl \
    --b artifacts/rag_sft_fair_preds_hybrid.jsonl \
    --out artifacts/compare_s1_rag_sft.json
else
  log "skip rag_sft fair eval"
fi

RFT_ADAPTER=artifacts/s1_sft
if have artifacts/compare_s1_rag_sft.json && have artifacts/rag_sft/adapter_config.json; then
  RFT_ADAPTER="$(python - <<'PY'
import json
from pathlib import Path
p = json.loads(Path("artifacts/compare_s1_rag_sft.json").read_text())
d = p["disagreement"]["delta_count"]
print("artifacts/rag_sft" if d >= 0 else "artifacts/s1_sft")
PY
)"
fi
log "RFT base adapter=$RFT_ADAPTER"

if ! have artifacts/oracle_gold_s1.json; then
  log "oracle missing-gold inject on S1"
  RET=artifacts/s1_fair_retrieval.json
  [[ -f "$RET" ]] || RET=artifacts/s0_retrieval.json
  python scripts/eval_oracle_gold.py --adapter artifacts/s1_sft --retrieval "$RET"
else
  log "skip oracle"
fi

if have artifacts/s4_grpo/adapter_config.json && ! have artifacts/s4_fair_preds_hybrid.jsonl; then
  log "fair eval S4"
  python scripts/eval_fair.py --adapter artifacts/s4_grpo --tag s4_fair
  python scripts/compare_preds.py \
    --a artifacts/s1_fair_preds_hybrid.jsonl \
    --b artifacts/s4_fair_preds_hybrid.jsonl \
    --out artifacts/compare_s1_s4.json
else
  log "skip S4 fair eval"
fi

if ! have data/rft/hotpot_rft.jsonl; then
  log "sample RFT data G=8 from $RFT_ADAPTER"
  python scripts/build_rft_data.py --adapter "$RFT_ADAPTER" --max-rows 2000 --g 8
else
  log "skip RFT data"
fi

if have data/rft/hotpot_rft.jsonl && ! have artifacts/rft/adapter_config.json; then
  nkept="$(python -c "import json; print(json.load(open('data/rft/hotpot_rft.meta.json'))['n_kept'])")"
  log "RFT kept=$nkept"
  if [[ "$nkept" -lt 50 ]]; then
    log "too few RFT rows; skip train"
  else
    python scripts/train_continue_sft.py --config configs/rft.yaml --adapter "$RFT_ADAPTER"
  fi
else
  log "skip RFT train"
fi

if have artifacts/rft/adapter_config.json && ! have artifacts/rft_fair_preds_hybrid.jsonl; then
  log "fair eval rft"
  python scripts/eval_fair.py --adapter artifacts/rft --tag rft_fair
  python scripts/compare_preds.py \
    --a artifacts/s1_fair_preds_hybrid.jsonl \
    --b artifacts/rft_fair_preds_hybrid.jsonl \
    --out artifacts/compare_s1_rft.json
fi

if have data/s4/hotpot_grpo.jsonl && ! have artifacts/grpo_diag.json; then
  log "GRPO reward diagnostic"
  python scripts/diag_grpo_reward.py --adapter artifacts/s1_sft --n 8 --g 4
fi

log "next-gpu finished"
python - <<'PY'
import json
from pathlib import Path
print("=== summary ===")
for p in [
    "artifacts/retrieval_curve_dev.json",
    "artifacts/oracle_gold_s1.json",
    "artifacts/compare_s1_rag_sft.json",
    "artifacts/compare_s1_s4.json",
    "artifacts/compare_s1_rft.json",
    "data/rft/hotpot_rft.meta.json",
]:
    path = Path(p)
    if path.exists():
        print(p, path.read_text()[:800])
        print("---")
PY
echo "DONE"
