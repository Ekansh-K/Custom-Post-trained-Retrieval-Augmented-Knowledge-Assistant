# Post-training log: Hotpot multi-hop RAG

What we ran, how we ran it, what the numbers did, and **why we think a stage failed**. Those “why” notes are **hypotheses**. They can be wrong. A gate fail only proves the recipe we shipped did not beat the previous checkpoint on this 300-id eval. It does not prove the paper method is useless, or that a better run of the same idea would also fail.

Eval is always the same **300 Hotpot ids** (seed 42) unless noted. Student is always **Qwen/Qwen3.5-9B** 4-bit NF4 QLoRA. Retriever default is frozen hybrid BM25 + `BAAI/bge-small-en-v1.5`, k=10, `data/indexes/hotpot` (5.23M BEIR docs).

Locked plan: `PROJECT_PLAN.md`. Per-stage plans: `docs/superpowers/plans/`.

## How to read a failure in this file

For each miss we write:

- **Tried:** the intent.
- **How:** the actual procedure (data, loss, hops, hardware).
- **Result:** numbers and gate.
- **Hypothesis for no success:** the story we currently like.
- **This hypothesis can be false.** Other stories that also fit the same log.

Fair eval, RAG-context SFT, RFT, R@k, gold-inject oracle, GRPO dump, presentation sweep, corpus-matched oracle rerank, and `bge-reranker-base` now exist. Still missing: S2 with a working hard-neg loss, GPT-4 RAFT CoT, search-format SFT, a stronger reranker (v2-m3). Leftover “why” notes stay hypotheses.

300 ids is a small eval. **0.01 EM is three questions.** Paired bootstrap 95% CIs on this set are about ±0.03 EM. S4’s old +0.01 “pass” and S5’s −0.003 “fail” are noise. Direction plus F1 plus extra logs is what we lean on.

**Historical S0–S5 numbers mixed decode budgets.** S0/S1 used 256 tokens and the short RAG prompt. S4/S5 used 64. S3 used the RAFT prompt and 512 tokens. The **fair table** (RAG prompt, 256 tokens, same 300 ids) is the one to cite for generator comparisons after S1. Historical rows stay as recorded.

## Setup that stayed fixed

- Domain: Wikipedia / Hotpot-style multi-hop QA. Second domain is not v1.
- Distillation and teaching writeup: out of v1.
- Metrics: Hotpot/SQuAD EM and F1, title Recall@k, Hit@k, `citation_support` (retrieved-title overlap, **not** answer-span support).
- Unsloth FastLanguageModel, Qwen3.5 VL processor unwrapped, `enable_thinking=False`.
- LoRA r=16 alpha=32. Must load with `PeftModel.from_pretrained`. Skipping that is a silent no-op (first S1 eval).
- Hardware: AWS `g6e.xlarge` L40S, then **g6.xlarge** L4, then **g5.xlarge** A10G 24GB (g6 capacity miss, 2026-09-24). Instance `i-0d8fe96d89c9bd20d`, us-east-1, **terminated 2026-09-25**. Account vCPU quota 6.

## Scoreboard, historical (mixed decode; do not cite vs each other)

| stage | what we trained | hybrid EM | hybrid F1 | Recall@10 | gate | keep as student |
| --- | --- | ---: | ---: | ---: | --- | --- |
| S0 | nothing (frozen RAG), 256 tok | 0.3967 | 0.5464 | 0.743 | pass (baseline) | base 4-bit |
| S1 | 20k short QA SFT, no passages, 256 tok | **0.4633** | **0.6037** | 0.743 | **PASS** | `artifacts/s1_sft` |
| S2 | hard-neg FT of bge-small | 0.4633 (index unchanged) | 0.6037 | 0.743 frozen / 0.650 trained dense | **FAIL** | frozen bge + `data/indexes/hotpot` |
| S3 | RAFT CoT SFT on S1, RAFT prompt, 512 tok | 0.4467 | 0.5841 | 0.743 | **FAIL** | still `s1_sft` |
| S4 | single-shot GRPO on S1, 64 tok | **0.4733** | **0.6077** | 0.743 | **PASS** (gate fiction) | `artifacts/s4_grpo` |
| S5 | multi-turn search GRPO on S4, 64 tok | 0.4700 | 0.6012 | 0.743, frac_searched **0** | **FAIL** | still `s4_grpo` |
| Majority G=8/16 | no train; vote S1 samples | 0.453 / 0.443 | | | **FAIL** vs greedy 0.467 | n/a |
| S4 EOS retry | GRPO, newline stop, 24 tok | **0.4733** | 0.6051 | 0.743 | **no lift vs S4** | still `s4_grpo` |

## Scoreboard, fair (RAG prompt, 256 tokens, 300-dev, 2026-09-20)

Same frozen hybrid. Paired vs S1. `delta_count` is extra exact matches minus losses. Bootstrap is 2000 resamples of the 300 paired EM scores.

| adapter | hybrid EM | hybrid F1 | closed-book EM | vs S1 EM | 95% CI | delta_count | keep |
| --- | ---: | ---: | ---: | ---: | --- | ---: | --- |
| S1 `s1_sft` | **0.4667** | **0.6042** | 0.2067 | — | — | — | **yes** |
| S3 `s3_raft` | 0.4567 | 0.5749 | 0.2100 | −0.010 | [−0.040, +0.017] | −3 | no |
| RAG-SFT `rag_sft` | 0.4433 | 0.5625 | 0.2133 | −0.023 | [−0.057, +0.007] | −7 | no |
| S4 `s4_grpo` | 0.4733 | 0.6077 | 0.2100 | +0.007 | [−0.010, +0.027] | +2 | no (noise) |
| S4-eos `s4_eos` | 0.4733 | 0.6051 | 0.2167 | +0.007 | [−0.020, +0.033] | +2 | no (noise) |
| RFT `rft` | 0.4767 | 0.6075 | 0.2067 | +0.010 | [−0.020, +0.040] | +3 | no (noise) |
| Oracle gold inject (S1, Hotpot gold text) | **0.6333** | **0.7784** | — | **+0.167** | — | +50 | diagnostic |
| Hybrid k=5, S1 | 0.4300 | 0.5654 | — | −0.037 | [−0.070, −0.003] | −11 | no |
| Dense k=5, S1 | 0.4133 | 0.5455 | — | −0.053 | — | — | no |
| Dense k=10, S1 | 0.4433 | 0.5808 | — | −0.023 | [−0.060, +0.013] | −7 | no |
| BM25 k=5, S1 | 0.4200 | 0.5562 | — | −0.047 | — | — | no |
| BM25 k=10, S1 | 0.4233 | 0.5696 | — | −0.043 | [−0.080, −0.007] | −13 | no |
| Corpus oracle rerank (gold in hybrid top-100) | **0.5167** | **0.6518** | — | **+0.050** | [+0.013, +0.087] | +15 | diagnostic |
| `bge-reranker-base` on hybrid top-100 | **0.5000** | **0.6307** | — | **+0.033** | [−0.003, +0.077] | +10 | **no test** (CI lo ≤ 0) |

S3 F1 CI vs S1: [−0.059, −0.002], excludes 0. RAG-SFT F1 CI: [−0.074, −0.013], excludes 0. Those two **hurt**. S4 / S4-eos / RFT EM CIs all include 0. Rerank CI barely includes 0; predeclared gate was lo > 0, so the 500-id test was **not** scored.

Closed-book never left ~0.21 after S1. RAG vs closed-book is still the large gap. After S1, **generator** post-training did not move hybrid EM outside noise. **Retrieval** completeness did: oracle +16.7 EM.

The only training stage that clearly worked remains **S1**.

## Stage 0. Frozen hybrid RAG

**Tried:** a frozen baseline every later stage has to beat. No weight updates.

**How:** build BEIR Hotpot corpus (5,233,329 docs), BM25, 384-d bge-small embeddings as mmap, byte-offset docstore. Hybrid RRF k=10, rrf_k=60. Greedy 4-bit 9B, short RAG prompt.

| retriever | R@10 | EM | F1 |
| --- | ---: | ---: | ---: |
| BM25 | 0.653 | 0.403 | 0.546 |
| dense | 0.683 | 0.410 | 0.544 |
| hybrid | **0.743** | 0.397 | 0.546 |
| closed-book | 0 | 0.153 | 0.261 |

Hybrid wins Recall@10. Dense wins EM slightly. Rule: keep hybrid unless BM25 beats it on **both** Recall@10 and EM. Hybrid stayed default. Hit@10 0.953 is misleading: two gold titles per question. Both in top-10 on **160/300**, one on 126, none on 14.

**Hypothesis for “hybrid EM < dense EM”:** RRF adds BM25 noise that the reader cannot ignore. **Can be false:** 300-id noise, or dense just ranks the answer-bearing sentence higher when it hits.

Reports: `artifacts/s0_report.md`, `artifacts/s0_metrics.json`, `artifacts/s0_retrieval.json`.

## Stage 1. Plain domain SFT

**Tried:** teach Hotpot answer style and domain language with ordinary SFT, no RAG in the train prompt, so later RAFT has a fair imitation baseline.

**How:** 20k train chat rows, eval ids excluded, user=question, assistant=short gold answer. 400 QLoRA steps, ~20 min, ~9 GB. First eval copied S0 to 4 decimals because `load_adapter` did not wrap a non-Peft model. Fixed with `PeftModel.from_pretrained`.

**Result:** hybrid EM 0.397 → **0.463**, F1 0.546 → **0.604**, closed-book 0.153 → **0.203**. Recall@10 unchanged. Gate **PASS**. Adapter `artifacts/s1_sft`.

**Hypothesis for success:** the base 9B was not aligned to short Hotpot spans; SFT mostly fixed format and a bit of memorization. **Can be false:** it also learned to ignore distractors by accident, or the 300 ids overlap train-like entities. We did not run a “format-only” control.

## Stage 2. Hard-negative dense FT

**Tried:** make dense retrieval better than public bge-small on this corpus by training on hard negatives, then rebuild hybrid.

**How:**
1. Mine (query, gold title, hard-neg title) from frozen-dense top-20 on 8000 train questions, 2 negs, 32k triples. Hard-neg = high-ranked title that is not a Hotpot supporting-fact title.
2. Train bge-small with TripletLoss. Collapse: dense Recall@10 **0.017**.
3. Retrain from original `BAAI/bge-small-en-v1.5` with MultipleNegativesRankingLoss on unique query-gold pairs, 1 epoch, batch 16, lr 2e-5.
4. Re-encode 5.23M docs into `data/indexes/hotpot_s2`. Compare BM25 / frozen dense / MNRL dense / hybrid±new dense.

**Result:** MNRL dense R@10 **0.650** vs frozen **0.683**; hybrid **0.728** vs **0.743**. Gate **FAIL**. Keep frozen bge and `data/indexes/hotpot`.

**How (bug, now fixed in code, not re-run):** the miner wrote `neg_text`, but MNRL training dropped it and used only `(query, positive)` with in-batch negatives. So the published S2 fail is “small-batch MNRL on Hotpot positives regressed,” not “hard-negative training failed.” Trainer now keeps the mined neg as an extra MNRL text, uses Cached MNRL with a larger batch, and holds out queries for a retrieval dev split. That retry has not been run on GPU.

**Hypothesis for no success:** the public checkpoint was trained on ~200M pairs with in-batch negatives up to batch 19,200. Our 8k queries and batch 16 are too small. Top-20 “hard negs” on a 2-gold multi-hop qrel are often false negatives (related pages). Triplet + default margin on L2-normalized embeddings can collapse (FaceNet). The discarded-neg bug is a separate, confirmed code error.

**This hypothesis can be false.** Other fits:
- The mine was too hard or too easy in a way MNRL does not care about, and a mid-band (ranks 60–300) would have worked.
- bge-small is already near a ceiling on this 5.23M Wikipedia dump; no amount of Hotpot triples would win.
- We should have trained bge-base / a larger batch with GradCache, not “8k is too few” as the whole story.
- Eval 300 is too small to call 0.650 vs 0.683 a real regression.

We did not run those controls. “Tiny data vs 200M pairs” is the best story we have, not a proof.

## Stage 3. RAFT SFT

**Tried:** teach the generator to read gold paragraphs, ignore distractors, and quote evidence (Zhang et al. 2024 RAFT), then eval with the same frozen hybrid as S1.

**How:** continue `s1_sft`. Build 20k packs from Hotpot distractor-train **context** (not live retrieval). P=0.8 keep all gold paras + 4 distractors; P=0.2 drop gold. Target CoT is a **template** from `supporting_facts` sentences (`##begin_quote##` … `##Answer:`), not GPT-4. Train 400 steps, max_seq 4096. Eval: live hybrid k=10, RAFT prompt, parse `##Answer:`, 512 new tokens.

**Result:** hybrid EM **0.4467** vs S1 **0.4633**, F1 0.584 vs 0.604. Closed-book 0.203 → 0.207. Recall@10 unchanged. Gate **FAIL**. Keep `s1_sft`.

**How (bug, now fixed in code, then we ran a different train):** on the 20% omit-gold rows the target still quoted gold sentences that were not in the prompt. That trains fabricated evidence. Builder now skips omit-gold by default. RAG-context SFT (`scripts/build_rag_sft_data.py`) **was** run on 2026-09-20. It also lost (fair hybrid EM 0.443 vs S1 0.467). See the fair campaign.

**Hypothesis for no success:** we did not run the paper’s RAFT. Paper CoT is GPT-4. Paper Llama-2-7B Hotpot RAG is 0.03; RAFT 35. Our S1 DSF+RAG was already 0.46. Train used oracle 10-packs; test used noisy hybrid (Recall@10 0.743). Prompt change (quotes vs short phrase) can tax EM even if extract works. The fabricated-quote bug is a confirmed code error and a separate possible cause.

**This hypothesis can be false.** Other fits:
- GPT-4 CoT would not have helped this 9B either; RAFT’s Hotpot win is format recovery on a broken Llama baseline, and we already had format from S1.
- 400 steps / 20k rows under-trained the stencil, and more steps would have passed the gate.
- `##Answer:` extract still ate some EM (we never dumped 300 parsed vs raw generations).
- The 1.7 EM drop is five questions and could be seed noise; F1 also fell, which argues against pure noise, but does not pick among the stories above.

Fair re-eval on 2026-09-20 **did** run S3 weights with the S1 short-answer RAG prompt and 256 tokens: hybrid EM 0.457 vs S1 0.467, F1 0.575 vs 0.604. Prompt tax is not the whole story. The adapter is worse on the same prompt. GPT-4 CoT still was not tried.

## Pass@16 (headroom, not a training stage)

**Tried:** see whether greedy is leaving correct short answers on the table given the **same** hybrid pack.

**How:** S1 adapter, frozen hybrid, 16 samples, temperature 1.0, 64 new tokens. Same 300 ids.

| slice | n | greedy EM | Pass@16 |
| --- | ---: | ---: | ---: |
| both gold in top-10 | 160 | 0.631 | **0.869** |
| one gold | 126 | 0.294 | 0.508 |
| no gold | 14 | 0.143 | 0.143 |
| overall | 300 | 0.467 | **0.683** |

**Hypothesis:** +0.24 on both-gold is a **reader/selection** gap, not a retrieval gap. Search cannot add docs that are already there.

Fair campaign later: RFT on the working generate path did **not** harvest that gap (0.477 vs 0.467, CI includes 0). Majority already showed the correct span is not the mode. Pass@16 is real; it is not a GRPO/RFT-shaped target on this student.

**This hypothesis can be false.** Other fits:
- Pass@16 counts “at least one of 16 matches gold.” That can be a rare sample, not a mode the policy can learn.
- Majority vote later showed the mode is often **wrong**, which supports “rare sample,” not “GRPO will harvest 0.24.”
- 64-token samples may include the gold span as a substring that `extract_final_answer` sometimes catches and greedy does not. Then the 0.24 is an extract artifact.

## Stage 4. Single-shot GRPO

**Tried:** RLVR on exact match, one retrieve then answer, so greedy climbs toward Pass@G. Frozen retriever. Continue S1.

**How:** 4000 hybrid train packs (eval ids out, drop first-pack zero-gold). TRL `GRPOTrainer`, EM reward after `extract_final_answer`. Target G=8; **16 GB host RAM** OOM (CUDA shmem), not L4 VRAM. Finished G=4, 200 steps, ~50 min, ~11 GB GPU, lr 5e-6, beta 0.04, max_completion 64.

**Result:** hybrid EM **0.4733** / F1 **0.6077** vs S1 0.4633 / 0.6037. Recall@10 unchanged. Gate **PASS** on the written rule. Train log: after a few steps, reward mean 0, `frac_reward_zero_std` 1, completion_length 64, no EOS.

**Hypothesis for little success:** generations never stopped, so EM stayed 0 in-group, advantages vanished, GRPO was a no-op after warmup. The +0.01 is not the +0.24.

**This hypothesis can be false.** Other fits:
- Reward logging is wrong (completion text not what EM saw) and the policy did update a little, which matches +0.01.
- G=4 is too small to estimate advantages even with EOS.
- EM is too sparse on Hotpot; the policy needs F1 or cover-EM, not “64 tokens” as the main bug.
- S1 greedy is already near what G=4 GRPO can reach; Pass@16 is not a GRPO-shaped target (see majority).

Student after this stage: `artifacts/s4_grpo` (on disk, not git).

## Majority vote (self-consistency)

**Tried:** harvest Pass@G at eval with no training, by taking the most common normalized sample. If G=8 lifts, try G=16.

**How:** rescore `artifacts/s4_pass_at_k.json` (S1, already sampled). Majority = most common Hotpot-normalized string. Also “grounded pick”: prefer a sample whose normalized text appears in retrieved passage text.

**Result:**

| G | greedy | majority | grounded pick | Pass@G |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 0.467 | **0.453** | 0.380 | 0.613 |
| 16 | 0.467 | **0.443** | 0.347 | 0.683 |

Both-gold: greedy 0.631, majority 0.619, Pass@16 0.869.

**Hypothesis for no success:** the gold span appears in the set but is not the mode. The model is more consistent when it is wrong. Self-consistency does not harvest this Pass@G. Crude overlap pick prefers long passage-like strings, not short answers.

**This hypothesis can be false.** Other fits:
- `extract_final_answer` left 64-token unique rambles, so almost every sample is its own bucket and “majority” is just sample[0], which is worse than greedy.
- A better picker (span must be a *short* substring of a passage, or an NLI check) would harvest some of the 0.24. We only tried one overlap score.
- S1 samples are the wrong checkpoint; `s4_grpo` samples might vote better. We did not resample S4.

## Stage 5. Multi-turn search GRPO

**Tried:** let the student issue extra hybrid searches when the first pack is incomplete, then answer. Attack the 140/300 questions missing a gold title. **Not** meant to harvest both-gold Pass@16.

**How:** continue `s4_grpo`. Prompt allows `<search>query</search>`. Env runs hybrid, appends passages, max 2 extra hops. Last-turn REINFORCE with EM minus 0.2 if the tag is malformed. G=4 CUDA OOM on backward without checkpointing; retried G=2 + Unsloth checkpointing on the same L4. Train data: mix of first-pack partial/zero (up to 2000) and both-gold (up to 1000). No search-format SFT.

**Result:** 150 steps, 21 with mixed EM, logged hops **[0, 0]**. Eval EM 0.470, F1 0.601, `frac_searched` **0.000**, post-search recall **0.743**. Gate **FAIL**. Keep `s4_grpo`.

**Hypothesis for no success:** outcome EM never invents a new tool format. Papers that work (R1-Searcher and similar) SFT the search tag first, then RL. We skipped the cold start.

**This hypothesis can be false.** Other fits:
- The extra instruction line made the model ignore search and the mix of both-gold rows rewarded “just answer.”
- G=2 and 150 steps cannot discover a rare `<search>` action even with SFT.
- Hybrid second hop would not have helped anyway; then format SFT would raise `frac_searched` and still not raise EM.
- Eval prompt mismatch vs train last-turn loss.

We have strong evidence it **did not search**. We do not have evidence that search, if used, would have raised EM.

## S4 EOS retry

**Tried:** same GRPO as S4, but stop on newline and cap 24 new tokens, so completions can get nonzero EM and advantages.

**How:** continue `s4_grpo`, `configs/grpo_eos.yaml`, G=4, 200 steps, `artifacts/s4_eos`. Same 4000 jsonl. `generation_config.eos_token_id` set to model EOS plus newline ids. Train ~36 min. Eval: greedy hybrid + closed-book, `max_new_tokens=24`, same 300 ids.

**Result:** train `em_reward/mean` stayed **0** for the logged steps. Eval hybrid EM **0.4733** (identical to S4), F1 0.605 vs S4 0.608, closed-book 0.217 vs 0.210. Recall@10 0.743. **No lift.** Do not promote `s4_eos`. Keep `s4_grpo`.

**Hypothesis for no success:** newline-as-EOS and length 24 did not produce in-group EM, so advantages stayed zero and the policy did not move. Matching S4 EM is consistent with “same adapter, no update.”

**This hypothesis can be false.** Other fits:
- EOS ids never actually stopped Qwen (chat template / extra tokens), so we still clipped at 24 mid-span and EM stayed 0 in train, while greedy eval at 24 tokens happens to copy S4.
- Reward function and eval extract still disagree, so train was blind and eval luckily matched S4.
- 200 steps at G=4 cannot move a 9B LoRA even with a working reward.
- Identical 0.4733 is three-question granularity; we cannot tell “no change” from “tiny change that rounded to the same EM.” F1 went slightly down, which weakly supports no gain.

## Fair campaign, 2026-09-20

Locked protocol: `src/posttrain/eval/protocol.py` (RAG prompt, 256 new tokens, hybrid + closed-book). Hardware: same `g6.xlarge` L4, instance `i-0d8fe96d89c9bd20d`. Then **stopped** (not terminated). Public IP released.

The 300 seed-42 ids are now **dev**. A 500-id Hotpot validation test (seed 99, `data/eval/test_ids.json`) is disjoint from the 300. **Not scored.** Do not use it to pick methods.

### Retrieval curve

**Tried:** see whether gold titles sit in hybrid top-100 but not top-10, which is the only way a reranker to k=10 can help.

**How:** frozen hybrid, k in {10, 20, 50, 100}, same 300 questions. `scripts/eval_retrieval_curve.py`. Slice counts at k=10 drifted by two items vs the older Pass@16 file (162/124/14 vs 160/126/14). Same 14 zeros.

**Result:** R@10 **0.747**, R@20 0.808, R@50 0.850, R@100 **0.875**. Hit@10 0.953, Hit@100 0.993. `rerank_gap` = R@100 − R@10 = **0.128**.

**Hypothesis:** about 13 points of title recall are sitting between rank 11 and 100. A cross-encoder rerank of hybrid top-100 down to 10 is worth a run. **Can be false:** those extra titles may not carry the answer span, so EM might not move even if R@10 does. Oracle (below) says missing golds **do** move EM, so this is the strongest retrieval lead we have.

Report: `artifacts/retrieval_curve_dev.json`.

### Oracle missing-gold inject

**Tried:** upper bound for “if search/rerank actually delivered the missing supporting titles, could S1 answer?”

**How:** S1 adapter, hybrid top-10, prepend gold paragraphs from the Hotpot example that are missing from that pack. Same RAG prompt, 256 tokens. `scripts/eval_oracle_gold.py`. Mean injected titles 0.51 per question.

**Result:** hybrid EM **0.467 → 0.633**, F1 0.603 → 0.778. **+50 exact matches.** That is not noise.

**Hypothesis:** the leftover problem is mostly incomplete evidence in the pack, not “the 9B cannot read.” Search RL is still not justified as the *first* fix: S5 never searched, and a second hybrid hop using the original question often cannot invent the bridge title. Rerank (gold already in top-100) and title-expansion 2-hop are cheaper tests of the same hole.

**Can be false:** oracle uses Hotpot gold paragraph text, which can be cleaner than BEIR dump text. Some of the +0.17 might be nicer wording, not just “title present.” Still, this is the largest measured move after S1.

Reports: `artifacts/oracle_gold_s1.json`, preds jsonl.

### S3 on the RAG prompt

**Tried:** split format tax from adapter quality.

**How:** `eval_fair.py --adapter artifacts/s3_raft --tag s3_fair`. Same RAG prompt and 256 tokens as S1.

**Result:** hybrid EM 0.457 vs 0.467, F1 0.575 vs 0.604. delta_count −3. EM CI includes 0. F1 CI does not.

**Hypothesis:** S3 is a worse reader on the eval prompt, not only a quote-format mismatch. **Can be false:** 400 steps of quote CoT still leak into short-answer decoding enough to cost F1 without a true capability drop.

### RAG-context SFT

**Tried:** the train S1 skipped: same eval prompt, short gold answer, gold + 4 distractors from Hotpot train context. Teach reading, not quotes.

**How:** 20k rows, eval+test ids held out (800 ids). Continue `s1_sft`, 400 steps, max_seq 4096, lr 1e-4. `configs/rag_sft.yaml`, `scripts/train_continue_sft.py`. ~83 min.

**Result:** hybrid EM **0.443** vs S1 0.467, F1 0.562 vs 0.604. delta_count **−7**. F1 CI excludes 0. Closed-book 0.213 vs 0.207. Gate fail. Do not use `artifacts/rag_sft`.

**Hypothesis:** oracle distractor-train packs are the wrong distribution for noisy hybrid test packs, so the model learned a reading habit that does not transfer. Or 400 more SFT steps on long prompts washed the short-answer style. **Can be false:** lr 1e-4 was too high on an already-tuned LoRA; fewer steps / lower lr would have been flat rather than worse.

### S4 and S4-eos at 256 tokens

**Tried:** the historical S4 “pass” used 64 tokens vs S1 at 256.

**How:** `eval_fair.py` on `s4_grpo` and `s4_eos`.

**Result:** both **0.4733** hybrid EM vs S1 **0.4667**. +2 questions. Both CIs include 0. F1 CIs include 0. Closed-book 0.210 / 0.217 vs 0.207.

**Hypothesis:** S4 did not learn. Fair eval copies S1 within noise. The old gate pass was decode mismatch plus three-question granularity. **Can be false:** a real +2 exists and we cannot see it on n=300.

### RFT (rejection sampling SFT)

**Tried:** use Pass@16 the way it actually works: sample several answers on **train** packs, keep EM or F1≥0.8, SFT those short answers on the eval prompt.

**How:** S1 adapter (RAG-SFT had already lost). Frozen hybrid k=10, drop zero-gold. 2000 packs, G=8, T=1.0, 64 new tokens. Kept 1467 (73%): 1433 EM, 34 high-F1. Continue S1, 200 steps, lr 1e-4. `scripts/build_rft_data.py`, `configs/rft.yaml`. Sampling ~2.4 h, train 40 min.

**Result:** hybrid EM **0.4767** vs S1 0.4667, F1 0.607 vs 0.604. delta_count **+3**. EM CI [−0.02, +0.04] includes 0. Closed-book unchanged 0.207.

**Hypothesis:** the kept samples are mostly things S1 already says greedily, so SFT cannot move greedy much. Majority vote already showed the correct span is often not the mode. RFT imitates successes and still lands in noise. **Can be false:** 200 steps / 1467 rows under-trained; more steps or sampling from a RAG-trained reader would lift. We doubt that given RAG-SFT already hurt.

Do not promote `artifacts/rft` over S1.

### GRPO minibatch dump

**Tried:** log raw completions on the **eval generate path** (not TRL’s completion object), because train logs were all-zero reward while Pass@16 was not sparse.

**How:** 8 train GRPO rows, G=4, T=1.0, 64 tokens, `scripts/diag_grpo_reward.py`, adapter S1. `data/s4/hotpot_grpo.jsonl` exists on the GPU disk.

**Result:** 8 groups, **2 mixed** (frac 0.25). Completions were already short (1–2 words), not 64-token rambles. Some groups were all-1 (easy EM).

**Hypothesis:** exact-match is dense enough for GRPO **if** generation matches eval. The S4/S4-eos train loop (TRL completions, stop ids, length 64/24) was not that path. Do not spend more GPU on that GRPO code until a train dump shows mixed rewards. RFT already used the working generate path and did not beat S1.

**Can be false:** n=8 groups is tiny; train jsonl may be easier than the 300-dev.

Report: `artifacts/grpo_diag.json`.

## RAG close-out, 2026-09-24 (g5.xlarge A10G)

Same S1 adapter, RAG prompt, 256 tokens, 300-dev. Candidate pools frozen in `artifacts/retrieval_cache_dev.json` (and test ids in `retrieval_cache_test.json`, never generated).

### Cache

**Tried:** freeze hybrid / BM25 / dense top-100 so later k-slices and rerank are reproducible.

**How:** `scripts/cache_retrieval.py`, k=100. Dev 300 in 291s. Test 500 in 386s (ids only).

**Result (dev):**

| pool | R@10 | R@100 | both-gold@10 | nDCG@10 |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 0.653 | 0.772 | 0.393 | 0.625 |
| dense | 0.683 | 0.838 | 0.457 | 0.640 |
| hybrid | **0.747** | **0.875** | **0.540** | **0.703** |

Test (ids only, no generate): hybrid R@10 0.710 / R@100 0.832; dense 0.660 / 0.778; BM25 0.612 / 0.765. Do not cite test EM. There is none.

### Presentation sweep

**Tried:** maybe S1 prefers fewer or denser packs than hybrid k=10, since S0 dense beat hybrid on base-model EM.

**How:** `scripts/eval_from_cache.py` on cached pools. Hybrid k=10 is the existing `s1_fair` 0.467.

**Result:** every other pack **lost** to hybrid k=10.

| pack | EM | F1 | R@k | vs S1 EM | 95% CI |
| --- | ---: | ---: | ---: | ---: | --- |
| hybrid k=10 (s1_fair) | **0.467** | 0.604 | 0.747 | — | — |
| hybrid k=5 | 0.430 | 0.565 | 0.692 | −0.037 | [−0.070, −0.003] |
| dense k=10 | 0.443 | 0.581 | 0.683 | −0.023 | [−0.060, +0.013] |
| dense k=5 | 0.413 | 0.545 | 0.627 | −0.053 | (no paired file) |
| BM25 k=10 | 0.423 | 0.570 | 0.653 | −0.043 | [−0.080, −0.007] |
| BM25 k=5 | 0.420 | 0.556 | 0.582 | −0.047 | (no paired file) |

Hybrid k=5 and BM25 k=10 CIs exclude 0 (real drops). Dense k=10 CI includes 0. Fewer passages did not help this reader.

Keep hybrid k=10 as the default pack for S1.

### Corpus-matched oracle rerank

**Tried:** upper bound for reranking the **actual BEIR** hybrid top-100. Different from gold-inject, which pasted Hotpot distractor paragraphs (0.633).

**How:** if a gold title appears in the cached 100, put it first, then the rest of the pool, take 10. Generate S1.

**Result:** EM **0.517**, F1 0.652, R@10 0.875 (same as R@100), both-gold 0.757, zeros 2. vs S1: +15 questions, EM CI [+0.013, +0.087].

**Hypothesis:** about +5 EM is sitting in the top-100 and is reachable without new search. The other ~12 points in the Hotpot-text oracle (0.63) are gold pages **not** in top-100, or cleaner paragraph text. A reranker cannot invent those.

### Off-the-shelf reranker

**Tried:** `BAAI/bge-reranker-base` scores `question` vs `title + passage` on hybrid top-100, keep 10, frozen S1.

**How:** `scripts/eval_rerank.py`. Cross-encoder 98s, generate 289s. Predeclared promote rule: paired EM CI **lower bound > 0**, then score the 500-id test once.

**Result:** EM **0.500**, F1 0.631, R@10 **0.850**, both-gold 0.713, zeros 4. vs S1: +10 questions, EM CI **[−0.003, +0.077]**. Recall almost matches the corpus oracle (0.850 vs 0.875). EM is 1.7 points short of that oracle (0.500 vs 0.517).

**Gate: fail.** CI lo is −0.003, not > 0. Did **not** touch the 500-id test.

**Hypothesis:** rerank is a real retrieval win (R@10 0.747 → 0.850) and a probable EM win that n=300 cannot certify under a strict CI gate. A stronger reranker (v2-m3) might close the 0.500 vs 0.517 gap. **Can be false:** the +10 is noise that happened to line up with recall; then v2-m3 would also sit on 0.47.

Reports: `artifacts/rerank_hybrid_metrics.json`, `compare_s1_rerank.json`, `oracle_rerank_metrics.json`.

## What we infer

1. **This 9B is already a decent short-answer Hotpot model after S1.** Extra SFT and RL did not add a reliable EM gain on the same packs.
2. **Retrieval is the only post-S1 lever that moved.** Gold-inject 0.63 (Hotpot text). Corpus-matched oracle rerank **0.517** (BEIR text, gold already in top-100). `bge-reranker-base` **0.500**, CI barely includes 0.
3. **S1 wants hybrid k=10, not smaller packs and not BM25/dense alone.** k=5 and BM25 k=10 hurt.
4. **About +5 EM is in hybrid top-100.** Rerank recovered most of the titles (R@10 0.85 vs 0.88) and most of that EM. Pages **not** in top-100 still need search or a better first-stage retriever.
5. **LLM-issued search is still a worse first bet than a stronger reranker.** S5 never searched. Title-expansion 2-hop is the remaining cheap retrieval idea.
6. **Pass@16 is real and not harvestable by consensus or RFT.**
7. **Do not start Stage 6/7.** `citation_support` is Recall@10.
8. **The 300 is burned.** The 500-id test is still unused because the rerank gate failed. Keep it that way unless you freeze a recipe first.

## Current student and index

- Generator: **`artifacts/s1_sft`**.
- Retriever: frozen hybrid k=10, **`data/indexes/hotpot`**. Optional: `bge-reranker-base` on hybrid top-100 (dev EM 0.50, not gated).
- Do not use `s3_raft`, `rag_sft`, `s5_search`, `hotpot_s2`.
- AWS instance **terminated 2026-09-25**. Disk (index, later adapters, caches) is gone. Local copy still has S1 weights, metrics json, and this log.

## What to do next (this Hotpot chapter is closed unless you reopen retrieval)

This was the last planned RAG job. If you reopen it:

1. Stronger reranker (`bge-reranker-v2-m3`) on the **same frozen** hybrid top-100 cache. Do not rebuild the 300. Gate the same way. Only then the 500-id test.
2. Title-expansion 2-hop for pages not in top-100.
3. Not more generator SFT/RL on this student.

## What not to do as a rescue of this eval

- Stage 6 citation reward / Stage 7 rubric.
- Coding GRPO or “teach it math with RL” **as a continuation of this Hotpot writeup**. That is a new project: new verifier, new data, new claim. Fine as a *separate* repo/chapter. It will not make Hotpot EM 0.47 into 0.63.
- Scoring the 500-id test now. Rerank missed the predeclared CI gate. Peeking would burn the only unused set.
- Another bge-small FT. Hybrid already beats dense on this reader.

## Files

- Plans: `docs/superpowers/plans/2026-09-17-stage1-plain-sft.md` through `2026-09-19-stage5-search-grpo.md`
- Historical tables: `artifacts/s0_report.md` … `s5_report.md`, `s4_eos_report.md`, `s1_majority_g8.md`, `s1_majority_g16.md`
- Fair metrics: `artifacts/s1_fair_metrics.json`, `s3_fair_metrics.json`, `s4_fair_metrics.json`, `s4_eos_fair_metrics.json`, `rag_sft_fair_metrics.json`, `rft_fair_metrics.json`
- Paired compares: `artifacts/compare_s1_*.json`
- Retrieval / oracle: `artifacts/retrieval_curve_dev.json`, `artifacts/oracle_gold_s1.json`, `artifacts/oracle_rerank_metrics.json`, `artifacts/retrieval_cache_summary_dev.json`
- Rerank: `artifacts/rerank_hybrid_metrics.json`, `artifacts/compare_s1_rerank.json`
- Presentation: `artifacts/pres_*_metrics.json`
- RFT meta: `data/rft/hotpot_rft.meta.json` (jsonl is on the GPU disk, gitignored)
- GRPO dump: `artifacts/grpo_diag.json`
- Held-out test ids (unscored): `data/eval/test_ids.json`, `test_meta.json`
- Pass@16 samples: `artifacts/s4_pass_at_k.json` (S1 adapter)

## Bottom line

One real training jump: S1 short SFT. One real retrieval jump: put better titles in the pack. Corpus-matched oracle rerank +5.0 EM (CI above 0). Off-the-shelf `bge-reranker-base` +3.3 EM (CI lo −0.003, not gated). Generator RL/SFT after S1 did not. This Hotpot RL stack is done. A stronger reranker or 2-hop is the only remaining Hotpot work; math/code RL is a different project.
