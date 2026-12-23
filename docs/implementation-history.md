# Implementation history

The [original release](../README.md#highlights) trained and evaluated a question-answering model. The work since then made it possible to search a persistent index, ask questions in a browser, inspect sources and measure how the same model behaves when the search space grows. The later experiments reused the original weights. They did not retrain Qwen.

## How a question gets answered

1. The laptop runs two searches at the same time. BM25 finds keyword matches. The BGE embedding model turns the question into a vector, and Qdrant finds passages with similar vectors. Each search returns 60 candidates.
2. Reciprocal rank fusion combines the two lists using rank positions. A cross-encoder reads the question alongside each of the top 20 passages and selects three. The server checks the passage text against the local index before returning it.
3. If generation is connected, Qwen can request up to two follow-up searches. It searches with the adapter off, then turns on the short-answer adapter to extract an answer from up to nine distinct passages. The browser shows the retrieved sources. A source link alone does not prove the answer is correct.

For example, a question about Aixam required finding its parent company first. Qwen then searched for the headquarters of Polaris Industries and answered "Roseau, Minnesota, USA". The [live browser check](generation-runtime.md#verification-boundary) returned six passages across those searches.

To follow a request through the code, start with the [API routes](../src/posttrain/api/app.py), then read [the full-index service](../src/posttrain/retrieve/beir_service.py) and [the search and ranking code](../src/posttrain/eval/beir.py). The [generation service](../src/posttrain/generate/service.py) handles the model and adapter.

## Which numbers can be compared?

Exact match counts answers that match the reference after normalization. Token F1 gives partial credit for overlapping words. Evidence coverage measures whether search found the annotated supporting material, even when the model answered incorrectly.

| Evaluation | Questions | Search corpus | Exact matches | Token F1 |
|---|---:|---:|---:|---:|
| Original release, gated model | 500 held out | 20,855 passages | 304 (60.80%) | 75.66% |
| Reconstructed development run | 256 | 20,855 passages | 206 (80.47%) | 86.78% |
| Full BEIR development run, default | Same 256 | 5,233,235 passages | 189 (73.83%) | 80.11% |
| Full BEIR development run, 40 candidates | Same 256 | 5,233,235 passages | 191 (74.61%) | 81.54% |

**Compare the last three rows with one another.** The original development bundle and training exclusion list were unavailable. The replacement questions come from public HotpotQA training data, so prior model exposure cannot be ruled out. The smaller corpus also included their original contexts by design. A higher development score does not show improvement over the original held-out test. The later experiments left the reserved test sets untouched.

## What changed and why

### 6 December 2026. Original model and training

The starting point was commit `d6158e6`. It already included hybrid search, LoRA fine-tuning on 427 verified reasoning traces, and 80 reinforcement learning updates using Dr. GRPO. The original team also tested switching a short-answer adapter on only for extraction. On the same 500 questions, the base system matched 142 answers, the step-60 reinforcement learning checkpoint matched 293, and the gated system matched 304. These are different configurations. The serving code uses the gated system and does not load the separate reinforcement learning checkpoint.

[Original test report](../artifacts/hotpot_qwen35_final_500_test_review.json) · [Training details](posttraining-results.md)

### 11 December. Persistent search and recovery

We moved dense retrieval into Qdrant so the index could survive restarts and be restored from a snapshot. We kept an in-memory reference to check whether the migration changed search quality. On the smaller corpus, exact scores agreed within tolerance for all 256 questions. Approximate search returned the same ordered top three on 255 questions. Both backends found all supporting titles on 197 questions. Restore and restart checks verified all 20,855 payloads and vectors.

[Migration measurements](qdrant-migration.md#measured-results) · [Storage verification](../artifacts/qdrant_migration_storage.json)

### 11 to 16 December. Browser search and live Qwen answers

We added a local FastAPI service, a search page and source links so a reader could inspect what search returned. The laptop has 6 GB of GPU memory. The original FP16 model loader requires two GPUs, so the laptop handles retrieval while a private Kaggle session can run Qwen on two T4s. Search works independently when generation is offline.

The initial GPU check verified the saved adapter and passed three answer checks and nine source comparisons. The smaller development run verified 894 passages. Of the 50 missed answers, 38 had all annotated sentences available. Manual review found 28 likely wording differences, 11 ambiguous cases and 11 substantive mismatches. We kept the original scores.

[API and browser controls](retrieval-api.md) · [GPU check](generation-runtime.md#completed-gpu-check) · [Review of misses](../artifacts/generation_development_review.json)

### 15 to 16 December. Search across the full BEIR HotpotQA corpus

The small index made it hard to tell how search would handle millions of unrelated passages. We built a disk-backed BM25 index, exported dense vectors in resumable chunks, and verified all 5,233,235 Qdrant records. The API checks each returned source against its local copy.

On the same 256 questions, initial searches with complete evidence fell from 197 to 147. Follow-ups raised the full-index count to 205, compared with 235 on the smaller index. The model lost 18 previously correct answers and gained one. In 13 of those losses, the full run no longer had all the supporting sentences. That made evidence retrieval a useful place to investigate.

The browser also gained a **Read related article** link when an answer matches a local article title. The [link check](../artifacts/beir_related_articles.json) verified 74 links. Six gave readers the last missing piece of annotated evidence. The model had already answered before the lookup, so those articles do not count as evidence Qwen saw.

[Index verification](../artifacts/beir_index_check.json) · [API check](../artifacts/beir_retrieval_api_smoke.json) · [Live Qwen check](../artifacts/live_generation_smoke.json) · [Paired answers](../artifacts/beir_generation_check.json)

### 16 to 20 December. How much evidence should Qwen see?

We varied two settings. The candidate count controls how many passages the cross-encoder scores. The passage count controls how many Qwen receives per search.

| Full-index experiment | Exact matches out of 256 | Decision |
|---|---:|---|
| 20 candidates, 3 passages | 189 | Keep as the default. |
| 40 candidates, 3 passages | 191 | Seven gains and five losses cost an extra 218 ms in median fusion and reranking time. Keep available for evaluation. |
| 40 candidates, 5 passages | 186 | Initial evidence coverage rose from 153 to 170 questions compared with 40/3, but five fewer answers matched. |

We then changed only the first search and kept the default follow-ups fixed. This isolated what the extractor did with extra passages. We reused 50 answers for the 20-candidate trial and 130 for the 40-candidate trial. The two trials shared 32 missing prompts, so 300 new predictions covered both. The [Kaggle job](https://www.kaggle.com/code/akshitad23/beir-qwen-five-passage-extraction?scriptVersionId=385144924) took 1,170 seconds. The local scorer validated all 300 predictions against the saved prompts. Each trial gained three matches and lost four, finishing at 188/256. The different follow-up policy explains why this experiment and the live five-passage run answer different questions.

[40-candidate comparison](../artifacts/beir_generation_rrf40_check.json) · [Five passages per search](../artifacts/beir_generation_rrf40_top5_check.json) · [Fixed follow-up scores](../artifacts/beir_extraction_scores.json)

To avoid losing predictions when a GPU session ends, the extractor saves a checkpoint after each prompt. A [scripted recovery test](../artifacts/beir_extraction_package_check.json) restored 73 answers in a fresh directory and processed the remaining 227. Restoring the completed file again required no new predictions.

### 16 to 17 December. Attempts to fix wrong answers

Adding the original question to follow-up searches recovered complete evidence for three questions and lost it for two. It also returned 131 fewer new titles. Replacing repeated titles left 90 of 119 follow-up questions with complete evidence, the same as before. We kept the original follow-up behavior.

We also tried expanding names and checking film credits against retrieved text. In an offline replay, the default run went from 189 to 192 matches. A second check started with correct reference answers for 90,179 training questions. The rules broke 369 of them. For example, they could return a real director from a different film mentioned in the question. We left automatic rewrites off. That stress test measures the risk of overwriting correct answers, not the model's accuracy.

[Follow-up comparison](../artifacts/beir_combined_queries.json) · [Answer review](../artifacts/beir_answer_review.json) · [Stress test](../artifacts/beir_answer_stress_check.json)

## Retrieval speed experiments, 16 to 20 December

These are separate measurements on the development laptop. The times cover different parts of the pipeline and cannot be added together. The median is the midpoint across questions. The 95th percentile shows how long the slower requests took, with about 5% taking longer.

| Change | Median before and after | What we learned |
|---|---:|---|
| [Approximate vector search](../artifacts/beir_ann_check.json) at HNSW effort 512 | 193.0 to 34.8 ms | The top 60 overlapped the exact reference by 98.82% on average. Five questions had different final top-three lists. Full-index search still uses exact lookup. |
| [Read each evidence file once](../artifacts/beir_shard_latency.json) | 80.9 to 66.5 ms | The reader checks and decodes the same bytes. All 750 shard comparisons agreed. Adopted. |
| [Run BM25 and vector lookup concurrently](../artifacts/beir_search_overlap_two_pass.json) | 836.2 to 741.2 ms | Across two passes, 211 of 256 requests were faster and all 768 passages matched. Adopted. |
| [Group similar-length passages for reranking](../artifacts/beir_rerank_padding.json) | 217.6 to 171.7 ms | Fewer padding tokens reduced reranking time by 21.1%. All top-three lists matched, although 2,463 of 5,120 FP16 scores changed. |

### 20 December. Does faster reranking make the whole search faster?

**Keep grouping optional.** The [live comparison](../artifacts/beir_search_overlap_padding.json) measured the full initial search from query encoding through source verification. It included local Qdrant, concurrent BM25 search, fusion and GPU reranking. It excluded HTTP, browser rendering and Qwen answer generation.

| Measurement | Original batches | Grouped batches |
|---|---:|---:|
| Median across all 256 questions | 578.5 ms | 528.9 ms |
| 95th percentile | 767.6 ms | 702.9 ms |
| Median on 128 questions where original ran first | 601.3 ms | 509.5 ms |
| Median on 128 questions where grouped ran first | 547.5 ms | 547.2 ms |

Grouping was faster for 183 of 256 questions. The overall median fell by 8.59%. Both paths returned the same ordered keyword results, merged candidates and final passages. All 768 passages also matched the saved reference. We checked the timing summary against the individual pairs. No answers were regenerated, so this run gives no new answer accuracy score.

The benchmark alternated modes and switched them for the second pass, with 255 other searches between repeat visits. Grouping won 121 of 128 comparisons when it ran second and 62 of 128 when it ran first. Cache state and other changes between passes may affect the result. The 21.1% improvement for reranking alone therefore does not predict the saving on a user's first search.

### 20 December. Repeat with the order reversed

The [second run](../artifacts/beir_search_overlap_padding_reverse.json) gave every question the opposite order. Median retrieval time fell from 570.1 to 527.1 ms (7.54%). Grouping won 128 of 128 comparisons when it ran second and 47 of 128 when it ran first. Again, all 768 passages matched the saved reference in order.

Across both runs, we averaged each question's two times for each mode. Grouping was faster on that measure for 234 of 256 questions. The median of those per-question averages fell from 571.8 to 528.1 ms (7.6%). The median saving calculated separately for each question was 40.9 ms. Only 108 questions were faster with grouping in both runs.

The repeat supports a typical speedup on this laptop. It also shows why run order matters. A second visit can benefit from cached data regardless of batch order. We still needed to check whether the changed FP16 scores could alter close rankings on new questions.

Use [the benchmark instructions](qdrant-migration.md#group-initial-passages-by-length) to reproduce the comparison. The default full-index service still reranks 20 candidates and returns three passages. The optional flag changes only how it batches the first search.

## 21 December 2026. Does grouping change which passages reach Qwen?

**Keep the original batches by default.** The earlier 256 questions produced identical passages. On a [separate sample of 512 questions](../artifacts/beir_padding_validation.json), grouping changed the third passage three times. The first two passages stayed in order for every question.

We selected questions from public HotpotQA training data by a fixed hash of each ID. We excluded reserved IDs, the earlier development set and duplicate normalized questions. The full index supplied one pool of 20 candidates per question. We scored that same pool in both batch orders and checked the returned passages against local copies. This comparison isolates batching from changes in the search results.

| Check | Result |
|---|---:|
| Scores that changed under FP16 | 4,723 of 10,240 |
| Identical ordered top three | 509 of 512 (99.41%) |
| Questions with all annotated titles in the top three | 295 of 512 in both modes |
| Questions with a different number of annotated titles | 0 |

All three changes occurred among the 40 questions where the original third and fourth scores were within 0.1. In each case their original gap was below 0.01.

| Question topic | Original third passage | Grouped third passage |
|---|---|---|
| Kensuke Sasaki and the Road Warriors | Diamond Ring (professional wrestling) | King Golf |
| Atom counts in two compounds | Propane torch | Propene |
| Host of the 49th Logie Awards | Logie Awards of 2004 | Logie Awards of 1997 |

For the Logie Awards question, both modes found the 2007 awards article and missed the article about Dave Hughes. Neither replacement supplied that missing title. A different third passage could still affect the model's answer or follow-up search. We did not run Qwen or use the held-out test here.

The [validation script](../scripts/check_beir_padding_sample.py) records each question ID, candidate pool digest, selected titles, score gaps and support counts. We independently checked all 512 records against the training annotations. The CPU suite passed 378 tests with 13 warnings.

## 21 December 2026. Rescore close rankings in the original batches

The previous experiment found three changes near the cutoff for the third passage. We added a fallback to `--group-initial-by-length`. If any adjacent scores among the top four differ by 0.1 or less, the service scores all 20 candidates again in their original batches. It uses the second result to preserve both passage selection and order. Follow-up searches stay unchanged.

We chose 0.1 because it covered the three observed changes using the grouped scores available at request time. This threshold is a heuristic. To check it on other examples, we extended the same deterministic training sample by 256 questions. All 512 earlier candidate pools and their original and grouped rankings matched the previous run.

| Sample | Grouping changed the top three | Fallback ran | Differences left after fallback |
|---|---:|---:|---:|
| Earlier 512 questions | 3 | 78 | 0 |
| Additional 256 questions | 2 | 34 | 0 |
| All 768 questions | 5 | 112 | 0 |

The [paired benchmark](../artifacts/beir_padding_guard.json) timed initial reranking on identical candidate lists, alternating which mode ran first. We verified the selected sources separately. The timings exclude search, HTTP and Qwen generation.

| Reranking time | Original | Grouped with fallback |
|---|---:|---:|
| Median | 231.4 ms | 196.6 ms |
| Mean | 232.7 ms | 225.3 ms |
| 95th percentile | 298.6 ms | 433.9 ms |

**Keep the fallback opt-in.** It restored all five changed rankings and was faster on 634 questions. Median time fell 15.0%, but 112 questions paid for a second pass. The mean fell only 3.2% and the 95th percentile rose 45.3%. This run checked passage agreement on development data. It did not measure answer accuracy or use the reserved test sets.

We recomputed the timing and agreement summaries from the individual records. The full CPU suite passed 386 tests with 13 warnings. See the [reproduction instructions](qdrant-migration.md#group-initial-passages-by-length) and [benchmark script](../scripts/check_beir_padding_guard.py).

## 21 December 2026. Rescore only the batches with close scores

The full fallback scored all 20 candidates again even when only two passages were close. The optional `--group-initial-by-length` path now repeats only the original batches containing those candidates. It includes any additional challengers within 0.1 of third place. Keeping each batch intact preserves the padding that the model used for the original comparison.

We [replayed the 112 development questions](../artifacts/beir_padding_selective.json) that triggered the fallback, alternating which method ran first. We checked the candidate lists against the earlier run and verified the selected passages against local files. Both methods reproduced the original top three in order on all 112 questions, including all five that grouping alone had changed. Selective retries scored 1,304 candidates again instead of 2,240. One question still needed all 20.

| Reranking on fallback questions | Full retry | Selective retry |
| --- | ---: | ---: |
| Median | 391.2 ms | 291.2 ms |
| Mean | 395.8 ms | 303.7 ms |
| 95th percentile | 518.0 ms | 436.4 ms |

Selective retries were faster on 111 of 112 questions. Median time fell by 25.6% in this subset. The other 656 questions skipped the fallback in the previous run and were excluded here. The timing covers grouped reranking and the retry. We did not measure overall retrieval latency or answer accuracy, or run reserved tests.

**Grouping remains optional.** New questions can still produce close scores that the 0.1 threshold misses. We checked the [benchmark](../scripts/check_beir_selective.py) summaries against the individual records. The CPU suite passed 394 tests with 13 warnings.

## 21 December 2026. Prepare a mixed comparison of initial retrieval

The previous replay measured only the 112 questions that needed a retry. To check how grouping affects a typical mix, we [fixed a sample of 1,024 questions](../artifacts/beir_selective_sample.json) from the pinned public training split. The first 768 match the earlier sample. The next 256 extend the same selection after excluding the original development questions, reserved IDs and duplicate questions.

The [live benchmark](../scripts/check_beir_selective_live.py) compares default retrieval with the optional selective fallback. It checks the keyword rankings and candidate lists before comparing the ordered passages. It records changed results even when the same three titles appear in a different order. The report separates the earlier and additional questions and shows median and 95th percentile retrieval times.

The CPU suite passed 396 tests with 13 warnings. A separate 128-question check with simulated scores exercised 64 retries, 64 searches without retries and recovery from a saved block. The live GPU comparison is pending because another workload occupied the GPU. These checks establish no new speed or answer accuracy result. Grouping remains optional.
