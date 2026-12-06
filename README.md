# Custom Post-Trained Retrieval-Augmented Knowledge Assistant

**Course:** 23AID472 Text Analytics — Amrita Vishwa Vidyapeetham (Team 4)  
**Team:** Akshita Dindukurthi (`BL.AI.U4AID24004`), C. Harshith Reddy (`BL.AI.U4AID24015`), Ekansh Khullar (`BL.AI.U4AID24075`)  
**Faculty Guide:** Prof. Priyanka Vivek

End-to-end LLM post-training and systems optimization pipeline for `Qwen/Qwen3.5-9B` operating as an open-book multi-hop retrieval-augmented knowledge assistant on HotpotQA.

## Highlights

- **Hybrid Retrieval & Environment Stack:** 256-token passage preservation, Hybrid BM25 + dense `BAAI/bge-small-en-v1.5` (Reciprocal Rank Fusion top-20) + `BAAI/bge-reranker-v2-m3` cross-encoder reranking (top-3), and graceful search-cap recovery (eliminating all episode aborts).
- **Stage 1 — Rejection-Sampled Reasoning-Trace Fine-Tuning (RFT):** Action-masked LoRA SFT (`r=8, alpha=16`, 86.6 MB adapter across 12 attention, MLP, and Gated DeltaNet projections) trained on 427 verified multi-hop trajectories harvested from 512 disjoint training questions (FP16 `GradScaler`, loss `0.1701 -> 0.0920`, 0 overflows).
- **Stage 2 — Native-BF16 Multi-Turn Dr. GRPO / DAPO RL:** 80 critic-free group RL updates (`G=4`) on an A100-40GB with verifiable composite reward (`0.5 EM + 0.5 F1 - penalties`), unbiased fixed-length advantage (`L=64`), asymmetric DAPO clipping (`[0.20, 0.28]`), dynamic zero-variance group skipping, and non-negative `k3` KL anchoring (`beta=0.02`).
- **Single-Model Dynamic LoRA Adapter Gating (`g2_gated_v2`):** Serves one frozen 9B backbone in GPU memory, disabling the LoRA adapter for multi-hop search exploration and enabling a short-answer SFT LoRA adapter for concise grounded extraction.
- **Systems Optimizations:** `flash-linear-attention` Triton kernels for Gated DeltaNet layers, batched Turn-1 rollouts, `logits_to_keep` selective action-token scoring (~40x LM-head memory reduction; 19.89 GiB peak A100 VRAM), dual-adapter PEFT sharing, and query-level retrieval caching.

## Final Held-Out 500-Question HotpotQA Test Results

Evaluated strictly once on 500 unseen HotpotQA validation questions (400 bridge, 100 comparison) over a 20,855-passage open-book corpus (verified in `artifacts/hotpot_qwen35_final_500_test_review.json`):

| Checkpoint | Overall EM | Token F1 | Relative Gain vs Base | Bridge EM | Comp. EM | Support | Calls | Aborts | Abstentions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `base_raw_96_bm25` (Untouched 9B) | 28.40% (142/500) | 0.3645 | Baseline | 25.50% | 40.00% | 32.0% | 149 | 191 | 193 |
| `stage2_drgrpo_step_060` (Unified RL) | **58.60% (293/500)** | **0.7295** | **+106.3% (2.06x)** | 55.50% | 71.00% | 89.2% | **175** | **0** | 15 |
| `g2_gated_v2` (Adapter-Gated) | **60.80% (304/500)** | **0.7566** | **+114.1% (2.14x)** | **57.75%** | **73.00%** | **90.6%** | 225 | **0** | **6** |

## Repository Layout

- `reports/IEEE_Report_Text_Analytics.pdf` — IEEE conference-style project report (plus `.tex` source and `reports/figures/`).
- `reports/Presentation_Text_Analytics.pptx` — 25-slide project presentation (plus `.pdf` preview).
- `src/posttrain/` — Core retrieval, multi-hop environment, LoRA SFT/RFT, Dr. GRPO RL trainer, and dynamic adapter-gating runners.
- `scripts/` — Training, evaluation, Kaggle launcher, and Colab A100 BF16 RL scripts (`run_stage2_colab_drgrpo.py`, `colab_qwen35_9b_multiturn_drgrpo.ipynb`, `launch_think_rft_sft.py`, `launch_final_500_test.py`).
- `configs/` — Experiment and pipeline configuration files.
- `tests/` — Unit test suite (`204 passed, 1 skipped`).
- `artifacts/` — Verified JSON evaluation and audit summaries.
- `data/eval/` — SHA-256 locked evaluation split IDs and metadata (see `data/README.md` for corpus rebuilding).
- `docs/hotpot-repair.md` — Detailed experiment log and verification trail.

## Running Tests

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
PYTHONPATH=src pytest tests -q
```
