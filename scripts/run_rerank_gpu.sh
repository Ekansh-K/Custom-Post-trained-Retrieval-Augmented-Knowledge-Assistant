#!/usr/bin/env bash
# RAG close-out: cache pools, presentation sweep, corpus oracle-rerank, off-the-shelf reranker.
# Score the 500-id test only if rerank EM CI lower bound is > 0 vs S1 hybrid k=10.
set -euo pipefail
cd /home/ubuntu/TA_Project
# shellcheck disable=SC1091
source /home/ubuntu/venvs/ta/bin/activate
export PYTHONPATH=src
export PYTHONUNBUFFERED=1
mkdir -p artifacts data/eval
LOG="${LOG:-artifacts/rerank_gpu.log}"

ts() { date -u +%FT%TZ; }
log() { echo "$(ts) $*"; }
have() { [[ -f "$1" ]]; }

exec >>"$LOG" 2>&1
log "begin rerank-gpu host=$(hostname) gpu=$(nvidia-smi -L 2>/dev/null | head -1 || true)"

if ! have data/eval/test_examples.jsonl; then
  log "rebuild 500-id test examples"
  python scripts/build_heldout_test.py
fi

if ! have artifacts/retrieval_cache_dev.json; then
  log "cache BM25/dense/hybrid top-100 on 300-dev"
  python scripts/cache_retrieval.py \
    --eval-examples data/eval/eval_examples.jsonl \
    --out artifacts/retrieval_cache_dev.json \
    --k 100
else
  log "skip dev retrieval cache"
fi

if ! have artifacts/retrieval_cache_test.json; then
  log "cache BM25/dense/hybrid top-100 on 500-test (ids only, no generate)"
  python scripts/cache_retrieval.py \
    --eval-examples data/eval/test_examples.jsonl \
    --out artifacts/retrieval_cache_test.json \
    --k 100
else
  log "skip test retrieval cache"
fi

# Presentation: S1 on cached pools. hybrid k=10 already exists as s1_fair.
for spec in "bm25:5" "bm25:10" "dense:5" "dense:10" "hybrid:5"; do
  ret="${spec%%:*}"
  k="${spec##*:}"
  tag="pres_${ret}_k${k}"
  if have "artifacts/${tag}_preds.jsonl"; then
    log "skip $tag"
    continue
  fi
  log "presentation $tag"
  python scripts/eval_from_cache.py \
    --eval-examples data/eval/eval_examples.jsonl \
    --cache artifacts/retrieval_cache_dev.json \
    --retriever "$ret" \
    --k "$k" \
    --tag "$tag"
  if have artifacts/s1_fair_preds_hybrid.jsonl; then
    python scripts/compare_preds.py \
      --a artifacts/s1_fair_preds_hybrid.jsonl \
      --b "artifacts/${tag}_preds.jsonl" \
      --out "artifacts/compare_s1_${tag}.json"
  fi
done

if ! have artifacts/oracle_rerank_preds.jsonl; then
  log "corpus-matched oracle rerank (gold in hybrid top-100 promoted)"
  python scripts/eval_from_cache.py \
    --eval-examples data/eval/eval_examples.jsonl \
    --cache artifacts/retrieval_cache_dev.json \
    --retriever hybrid \
    --k 10 \
    --mode oracle_promote \
    --tag oracle_rerank
  if have artifacts/s1_fair_preds_hybrid.jsonl; then
    python scripts/compare_preds.py \
      --a artifacts/s1_fair_preds_hybrid.jsonl \
      --b artifacts/oracle_rerank_preds.jsonl \
      --out artifacts/compare_s1_oracle_rerank.json
  fi
else
  log "skip oracle rerank"
fi

if ! have artifacts/rerank_hybrid_preds.jsonl; then
  log "bge-reranker-base on hybrid top-100 -> 10"
  python scripts/eval_rerank.py \
    --eval-examples data/eval/eval_examples.jsonl \
    --cache artifacts/retrieval_cache_dev.json \
    --retriever hybrid \
    --pool-k 100 \
    --k 10 \
    --reranker BAAI/bge-reranker-base \
    --tag rerank_hybrid
  if have artifacts/s1_fair_preds_hybrid.jsonl; then
    python scripts/compare_preds.py \
      --a artifacts/s1_fair_preds_hybrid.jsonl \
      --b artifacts/rerank_hybrid_preds.jsonl \
      --out artifacts/compare_s1_rerank.json
  fi
else
  log "skip reranker generate"
fi

PROMOTE=0
if have artifacts/compare_s1_rerank.json; then
  PROMOTE="$(python - <<'PY'
import json
from pathlib import Path
p = json.loads(Path("artifacts/compare_s1_rerank.json").read_text())
lo = p["em_bootstrap"]["ci95_lo"]
print(1 if lo > 0 else 0)
PY
)"
fi
log "rerank promote=$PROMOTE (need em CI lo > 0)"

if [[ "$PROMOTE" == "1" ]] && ! have artifacts/rerank_hybrid_test_preds.jsonl; then
  log "score untouched 500-id test once"
  python scripts/eval_rerank.py \
    --eval-examples data/eval/test_examples.jsonl \
    --cache artifacts/retrieval_cache_test.json \
    --retriever hybrid \
    --pool-k 100 \
    --k 10 \
    --reranker BAAI/bge-reranker-base \
    --tag rerank_hybrid_test
  python scripts/eval_from_cache.py \
    --eval-examples data/eval/test_examples.jsonl \
    --cache artifacts/retrieval_cache_test.json \
    --retriever hybrid \
    --k 10 \
    --tag s1_hybrid_test
  python scripts/compare_preds.py \
    --a artifacts/s1_hybrid_test_preds.jsonl \
    --b artifacts/rerank_hybrid_test_preds.jsonl \
    --out artifacts/compare_test_s1_rerank.json
else
  log "do not score 500-id test"
fi

log "rerank-gpu finished"
python - <<'PY'
import json
from pathlib import Path
print("=== summary ===")
for p in [
    "artifacts/pres_bm25_k5_metrics.json",
    "artifacts/pres_bm25_k10_metrics.json",
    "artifacts/pres_dense_k5_metrics.json",
    "artifacts/pres_dense_k10_metrics.json",
    "artifacts/pres_hybrid_k5_metrics.json",
    "artifacts/s1_fair_metrics.json",
    "artifacts/oracle_rerank_metrics.json",
    "artifacts/rerank_hybrid_metrics.json",
    "artifacts/compare_s1_rerank.json",
    "artifacts/compare_s1_oracle_rerank.json",
    "artifacts/compare_test_s1_rerank.json",
]:
    path = Path(p)
    if path.exists():
        print(p)
        print(path.read_text()[:700])
        print("---")
PY
echo RERANK_DONE
