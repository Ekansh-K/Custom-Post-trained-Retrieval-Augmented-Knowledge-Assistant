# Data layout

Stage 0 eval ids live here so later stages reuse the same 300 questions.

| Path | Git | What |
|------|-----|------|
| `data/eval/eval_ids.json` | yes | 300 validation ids, seed 42 |
| `data/eval/citation_ids.json` | yes | 80-id citation subset |
| `data/eval/eval_examples.jsonl` | yes | parsed eval questions |
| `data/eval/eval_meta.json` | yes | seed and counts |
| `data/eval/test_ids.json` | yes | 500 held-out validation ids, seed 99, disjoint from the 300 |
| `data/eval/test_meta.json` | yes | held-out sampling seed, exclusions, and role |
| `data/eval/test_examples.jsonl` | generated | rebuild with `scripts/build_heldout_test.py`; do not tune on these |
| `data/processed/corpus.jsonl` | no | BEIR Hotpot paragraphs, 5,233,329 docs, ~1.8GB |
| `data/processed/corpus.meta.json` | no | `corpus_source: beir_hotpotqa` |
| `data/indexes/hotpot/` | no | Built on VM 2026-09-01. Local copy skips `faiss_flat_ip.index` (duplicate of embeddings). |
| `artifacts/gpu_fit.json` | yes | Recorded probe lock: `Qwen/Qwen3.5-9B` |

Index on VM (measured): embeddings 7.5G, FAISS 7.5G, BM25 1.7G, doc_ids 123M. Total 17G. Lean local copy ~9.3G.

## Local storage on `/data`

On this machine, the Hotpot corpus and indexes were moved to the `/data` volume on 23 October 2026. The project paths are symlinks, so existing scripts and configs keep working:

| Project path | Storage location |
| --- | --- |
| `data/indexes` | `/data/TA_Project/data/indexes` |
| `data/processed` | `/data/TA_Project/data/processed` |

These files belong to this project. Keep `/data` mounted before running Hotpot data builders or retrieval. The data and local symlinks are ignored by Git and are not included in a clone. On another machine, restore these folders at the project paths or create equivalent symlinks to your storage volume. The GSM8K presentation demo does not need these Hotpot assets.

Stage 0 through Stage 5 and later controlled diagnostics have recorded reports under `artifacts/`. See `docs/posttraining-results.md` and `docs/project-status-assessment-2026-10-07.md` for results and limitations.

## Resume on a new GPU box

Clone this branch and install the case-study dependencies. Restore the corpus and indexes from your own copies, or rebuild them with `scripts/build_corpus.py` and `scripts/build_index.py`. Keep the committed evaluation IDs fixed. `scripts/build_heldout_test.py` reconstructs the held-out examples with seed 99 and excludes the development IDs. The corpus, indexes, and trained adapters are not included in Git.
