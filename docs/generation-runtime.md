# Original Qwen generation runtime

The API can run the existing `g2_gated_v2` inference policy with `Qwen/Qwen3.5-9B`. It disables the original short-answer LoRA adapter for multi-hop search, then enables it for answer extraction. It reuses `rollout_upgraded`, `deduplicate_passages`, `extract_answer_single_turn`, and the original FP16 loader. The RFT and Dr. GRPO training code is unchanged. Serving this policy does not perform training or load the separate Stage 2 RL checkpoint.

Generation is optional. Without a verified checkpoint and compatible runtime, retrieval remains available, `/v1/generation` reports `ready: false`, and `/v1/answer` returns `503`. The browser shows **Generate answer** only when the runtime reports readiness.

## Verified adapter source

The signed-in Kaggle account can access the private [original Gated V2 notebook](https://www.kaggle.com/code/akshitad23/ta-hotpot-qwen35-gated-v2). Its saved `upgrade-results/input-adapter` directory contains the 86.62 MB adapter and its configuration. The original notebook records this weight checksum:

```text
67dab8bb7174a516324159f53e2678c1490dc7a1fa8087aaf5e1be7a5af791d6
```

The serving configuration requires that checksum, a LoRA configuration for the pinned Qwen model, and the original model revision. It does not fall back to a base model, a new adapter, or a smaller model when checks fail. This laptop has one 6 GB GPU; the original loader requires two GPUs, with 10 GiB and 12 GiB available for model placement.

## Live answers with a private Kaggle session

Use this mode when the laptop can run retrieval but cannot fit the original FP16 model. The browser talks to the local API. The API connects to the notebook through [Kaggle Jupyter Server](https://www.kaggle.com/docs/notebooks#kaggle-jupyter-server). No inbound connection to the laptop is needed.

1. Start Qdrant and the local API from the repository root. The full index must already be prepared. Omit `--full-beir` to search the smaller reconstruction.

   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r requirements-kaggle-live.txt
   docker compose start qdrant
   .\.venv\Scripts\python.exe scripts\serve_retrieval_api.py --full-beir --kaggle
   ```

2. Wait for startup to complete. Open the [private notebook](https://www.kaggle.com/code/akshitad23/hotpot-qdrant-original-qwen-runtime/edit) with the original Gated V2 output attached, Internet enabled and two T4 GPUs selected. In **Run → Kaggle Jupyter Server**, choose **Start Session**. Leave the saved evaluation cells alone.
3. Copy the **VSCode Compatible URL**. Treat it as a password. Paste it only into **Connect Kaggle** on the [local search page](http://127.0.0.1:8000/). The API uses a separate kernel in that session. It installs the pinned dependencies, checks the adapter and configuration, then loads Qwen. Allow several minutes for the first connection.
4. Search for a question and click **Generate answer**. Local searches stay on the laptop. Generating an answer sends the original question and retrieved passages to the private session. Each of up to two model follow-ups runs against the same local index. The API checks the question, search history, model identity and evidence digest before displaying the answer. Use **Read source** to check the evidence.
5. Select **Disconnect Kaggle**, then stop the draft session in Kaggle to release the GPUs. Stop the API with Ctrl+C and run `docker compose stop qdrant` when done. If the notebook expires, start a fresh session and copy its new URL.

The API keeps the connection address in process memory. It accepts the session form only on loopback from the same origin. Keep the API local. A model or connection failure leaves local search available. The flags `--kaggle` and `--generation-config` select different runtimes and cannot be combined.

### Check live answers

With the full index connected, run `.\.venv\Scripts\python.exe scripts\smoke_live_generation.py` from the project root. Add `--port 8014` if you launched the local API on port 8014. The script submits three development questions, reads each returned source through the local API and compares the text, ID and rank with the answer evidence. It saves model and index identities, answers, follow-up queries, source IDs and elapsed times in `artifacts/live_generation_smoke.json`.

The [live check on 16 December 2026](../artifacts/live_generation_smoke.json) verified 18 distinct source records and matched all three development references. Checking the source ID and text establishes what the system retrieved. It does not establish that every claim follows from the passages.

| Development question | Generated answer | Follow-up searches | Sources checked | Elapsed |
|---|---|---:|---:|---:|
| Oberoi head office | Delhi | 0 | 3 | 15.84 s |
| Location of the company that bought Aixam | Roseau, Minnesota, USA | 1 | 6 | 16.94 s |
| 1999 French Open runner-up | Anna Kournikova | 2 | 9 | 27.03 s |

The French Open passage confirms that Kournikova reached the final. None of the nine sources confirms her birth date. One passage mentions 7 June 1981 as the last day of a different tournament. The three examples test the live workflow and cannot estimate accuracy on new questions.

### Check an answer against a related article

When the answer matches a local article title and appears in the retrieved text, **Read related article** opens that article if it is missing from the retrieved passages. For the French Open question, the Anna Kournikova article gives her birth date as 7 June 1981. Qwen generated the answer before the title lookup.

The [development check](../artifacts/beir_related_articles.json) verified 74 links to 70 distinct articles against the local index. The articles supplied missing supporting sentences for eight questions and completed the annotated evidence for six. Readers could find all annotated sentences for 211 of 256 questions. Qwen saw all of them for 205 questions and matched 189 reference answers. Twelve links accompanied answers that missed an exact match, so a matching title alone cannot confirm an answer.

With the full Qdrant collection running, use `.\.venv\Scripts\python.exe scripts\check_related_articles.py` to repeat the check on the saved development answers. It requires no Kaggle session.

## Batch evaluation on Kaggle

The private [runtime notebook](https://www.kaggle.com/code/akshitad23/hotpot-qdrant-original-qwen-runtime/edit) uses GPU T4 x2. It attaches the original notebook output and the private [runtime dataset](https://www.kaggle.com/datasets/akshitad23/hotpot-qdrant-generation-runtime-v1).

Build the upload files from the current working tree:

```powershell
.\.venv\Scripts\python.exe scripts\package_kaggle_generation.py
```

The files are written under `scratch/kaggle-generation/`. Import `original-qwen-generation.py` into Kaggle's Script editor, or import `original-qwen-generation.ipynb` into its Notebook editor. The archive contains current source, requirements, configuration, and the frozen 20,855-passage reconstructed corpus, vectors, and development questions. It excludes credentials, adapters, and reserved final-test files. The notebook verifies every packaged file, whether Kaggle keeps the archive or extracts it into the input directory.

The notebook imports the prepared vectors into file-backed Qdrant and uses exact dense search. This mode does not exercise the Docker server or HNSW. It preserves BM25 top 60, BGE top 60, RRF constant 60 selecting 20, and cross-encoder selection of three passages per retrieval call.

Run all cells to verify the adapter and GPUs, install pinned application dependencies while retaining Kaggle's CUDA-enabled PyTorch, import the index, and start the API inside Kaggle. The smoke check asks three reconstructed development questions and verifies the returned evidence against the source endpoint. It records answers, EM/F1 observations, model identity, fingerprints, and adapter checksums in `generation-smoke.json`. These are inference smoke observations, not historical score reproduction or a new final test.

The API process stops after the checks. Its log is `generation-api.log`. The notebook binds the API to loopback inside Kaggle. It does not create an external endpoint or connect the laptop UI to the remote session.

## Completed GPU check

The private [saved version 3](https://www.kaggle.com/code/akshitad23/hotpot-qdrant-original-qwen-runtime?scriptVersionId=381407890) contains the completed interactive run and its output files. It verified the original adapter checksum, both Tesla T4 GPUs, all 90 packaged files, and the 20,855-passage import. The original FP16 loader loaded Qwen successfully. All three answer requests and nine source comparisons passed. The API shut down after the checks, and the GPU session is off.

The [downloaded GPU report](../artifacts/generation_kaggle_smoke.json) records these development observations:

| Question | Answer | EM | Token F1 |
| --- | --- | --- | --- |
| Which magazine started first? | Arthur's Magazine | 1 | 1.0 |
| Where is the Oberoi company's head office? | Delhi | 1 | 1.0 |
| Who was Milhouse named after? | President Richard Nixon's middle name | 0 | 0.5 |

The third answer adds words beyond the gold answer, `President Richard Nixon`. These three questions are a smoke check, not a quality benchmark. Each answer used the initial retrieved passages without a follow-up search. Scripted tests cover the follow-up tool path. The [integration report](../artifacts/generation_integration_check.json) records the CPU and browser checks and their limits.

## Evaluate the locked development set

Build the full-development notebook separately from the smoke upload:

```powershell
.\.venv\Scripts\python.exe scripts\package_kaggle_generation.py --development --output scratch/kaggle-development
```

Upload its archive as a new private dataset version and import `original-qwen-development.py` into the Kaggle editor. Keep the original adapter input and select GPU T4 x2. The notebook verifies the frozen manifest and evaluates exactly its 256 development questions with the existing policy settings. It does not load reserved test files or reproduce the unavailable historical development bundle.

For the full run, choose **Save Version**, **Save & Run All**, and **Run with GPU for this session**. The saved job continues independently of an interactive browser session. Open that version's logs to monitor it. An interactive run can stop when its session ends; a saved job also preserves its output files when it finishes.

The evaluator runs in a fresh Python process so it sees the dependencies installed by the setup cell. This avoids mixing newly installed NumPy files with the notebook kernel's previously loaded NumPy.

Each verified answer is saved atomically under `generation-development-<package-prefix>/results/`. Its `summary.json` records progress, EM, token F1, abstentions, stop reasons, source verification, and follow-up counts. The request uses the API's existing whitespace normalization while results retain the original question and frozen data hash. An interrupted run can reuse the same output directory. Resume checks the development hash, selected IDs, package, original adapter configuration, model, and pipeline before reusing answers. Restore the saved directory into the same working location before resuming in a new Kaggle session. Changed packages use separate directories. The final summary has `complete: true` only after every selected question passes response and source checks.

On a compatible machine with the original API already running, the same evaluator is available directly:

```powershell
.\.venv\Scripts\python.exe scripts\eval_generation_dev.py --output artifacts/generation-development
```

Use `--limit 3` for a smoke check in a separate directory. Empty model answers count as abstentions; API or source-integrity failures stop the run and retain its verified progress.

## Completed development evaluation

On 12 December 2026, [saved Kaggle version 4](https://www.kaggle.com/code/akshitad23/hotpot-qdrant-original-qwen-runtime?scriptVersionId=381865752) completed all 256 locked reconstructed development questions on two Tesla T4 GPUs. The saved job finished successfully in 3,199.2 seconds and has no active GPU session. It used the verified original adapter, pinned model revision, and existing generation settings with file-backed Qdrant exact search.

| Observation | Result |
| --- | --- |
| Exact match | 206 / 256, 80.47% |
| Mean token F1 | 86.78% |
| Follow-up searches | 94 across 84 questions |
| Verified returned passages | 894 |
| Abstentions | 0 |
| Median answer request | 8.93 seconds |

The [complete report](../artifacts/generation_kaggle_development.json) retains every answer, gold answer, search query, source passage, score, and runtime fingerprint. Independent local verification recomputed EM and F1, matched all 256 IDs and original questions to the frozen development file, and matched all 894 returned passages and source IDs to the local index artifact. The [verification record](../artifacts/generation_development_check.json) records those checks and the 261 passing regression tests.

These scores establish a reconstructed development baseline. The original custom development bundle and training-exclusion list remain unavailable, so the scores do not reproduce the historical experiment or establish an unseen-data result. The reserved final test was not run. Request times are observations from this batch run.

## Review of the 50 exact-match misses

The [question-by-question review](../artifacts/generation_development_review.json) compares the returned passages with the annotated supporting sentences under each title. The check ignores whitespace differences. The first three results come from the initial query. The remaining results come from follow-up searches.

| When all supporting sentences were present | Questions | Exact matches | Misses |
| --- | ---: | ---: | ---: |
| Initial search | 197 | 165 | 32 |
| After a follow-up | 38 | 32 | 6 |
| Still incomplete after the last search | 21 | 9 | 12 |

Manual review found 28 likely wording or alias differences, 11 ambiguous questions or questionable annotations, and 11 substantive mismatches. For example, the model answered `1941` when asked for a year, while the reference gives the full date. In another case, the model returned the poem `Widsith` even though the passage names the requested book, the `Exeter Book`.

Five of the 11 substantive mismatches lacked some evidence. The other six had all annotated sentences. These counts describe what the API returned. They cannot establish which passage the model used. The review leaves EM and F1 unchanged.

## Full BEIR comparison

The [full-corpus evaluation](../artifacts/beir_generation_development.json) used the same 256 reconstructed development questions, original Qwen3.5-9B weights, gated adapter and two-search limit. The laptop ran exact Qdrant search, BM25, fusion and reranking. Two Kaggle T4 GPUs ran the model. The [verification report](../artifacts/beir_generation_check.json) links all three successful private runs and records the per-question changes.

| Measure | 20,855 passages | 5,233,235 passages |
| --- | ---: | ---: |
| Exact matches | 206 (80.47%) | 189 (73.83%) |
| Mean token F1 | 86.78% | 80.11% |
| Questions with complete evidence after initial search | 197 | 147 |
| Questions with complete evidence after all searches | 235 | 205 |
| Follow-up searches | 94 | 144 |

The larger corpus retained 188 exact matches, lost 18 and gained one. In 13 of the 18 losses, the smaller run had all annotated supporting sentences and the full run did not. This association does not establish the cause of each error. The smaller corpus included the questions' original contexts by design. Neither run used the reserved final test.

### Repeat the staged evaluation

1. Complete the [full retrieval evaluation](qdrant-migration.md#build-and-evaluate-the-full-index). Leave the local Qdrant container running through the final follow-up.
2. Run `scripts/eval_beir_generation.py` with the project Python environment. It prints the directory containing `beir-round.py` and an equivalent notebook. The package includes code, questions and retrieved passages. Reference answers stay local.
3. Import the script into a private Kaggle notebook with two T4 GPUs, internet access and the original Gated V2 notebook output attached. Save and run all. Download `beir-round.json` after the version succeeds.
4. Run `scripts/eval_beir_generation.py --result <path-to-beir-round.json>`. It checks the submitted package, adapter, returned IDs and evidence. If the planner requested more evidence, the script runs those searches locally and prepares the next round. Repeat until all 256 answers are verified.

The model restarts the original greedy rollout for each pending question with its verified search results available. A new query pauses that question until the next round. Completed answers stay unchanged. This process avoids exposing the local database to the internet. Per-answer GPU timings exclude the pauses and local retrieval time.

Version 5 stopped before inference because the entry point passed a dictionary to the configuration loader. The corrected version writes the mounted adapter location to a YAML file. Versions 6, 7 and 8 completed 137, 94 and 25 answers respectively. All 1,081 returned passages matched the local evidence, covering 1,078 distinct Qdrant sources.

### Compare 40 rerank candidates

The [40-candidate run](../artifacts/beir_generation_development_rrf40.json) used the same 256 development questions, full index, Qwen model and Gated V2 adapter. Both runs returned three passages per search.

| Measure | 20 candidates | 40 candidates |
| --- | ---: | ---: |
| Exact matches | 189 (73.83%) | 191 (74.61%) |
| Mean token F1 | 80.11% | 81.54% |
| Questions with complete evidence after initial search | 147 | 153 |
| Questions with complete evidence after all searches | 205 | 209 |
| Follow-up requests | 144 | 141 |
| Median initial fusion and reranking time on this laptop | 358 ms | 576 ms |

The [paired comparison](../artifacts/beir_generation_rrf40_check.json) found seven new exact matches and five lost matches. Five of the seven gains came with newly complete evidence. Three of the five losses came with missing evidence. The net gain of two answers on this development set gives little reason to add 218 ms to median fusion and reranking time by default.

Kaggle versions 9, 10 and 11 completed 137, 99 and 20 answers. Two questions repeated a follow-up query, so 141 requests required 139 local searches. All 1,049 returned passages matched 1,046 distinct Qdrant sources. The reserved final test was not run.

Use `--rerank-candidates 40` on both `scripts/eval_beir_retrieval.py` and `scripts/eval_beir_generation.py`, including each `--result` command. This doubles the number of candidates scored on initial and follow-up searches. The model still receives three passages per search. The default remains 20.

The evaluator writes `initial_rrf40.json` and adds `_rrf40` to the retrieval and generation report names. Each run has its own directory under `scratch/full-beir/rounds`, named after the first 16 characters of its retrieval results hash. Use the directory printed by the generation script. It checks the selected candidate count and retrieval report before preparing a packet.

### Compare three and five passages per search

For the five-passage experiment, pass `--rerank-candidates 40 --passages 5` to both evaluation scripts and every `--result` command. Compare the reports ending in `_rrf40_top5.json` with the three-passage reports ending in `_rrf40.json`. The search service and evaluation defaults stay at 20 candidates and three passages.

The experiment changes how many passages each initial and follow-up search returns. The planner still has a 768-token observation limit for each follow-up. The answer extractor keeps the first nine distinct passages across all searches, so a second search can return passages that never reach the extractor.

The [initial retrieval comparison](../artifacts/beir_rrf40_top5_check.json) found the same first three passages in the same order for all 256 questions. Adding two passages raised complete supporting sentence coverage from 153 to 170 questions. The [retrieval run](../artifacts/beir_retrieval_development_rrf40_top5.json) verified all 1,280 passages. These counts measure evidence coverage before generation.

With 40 candidates, five passages improved evidence coverage but reduced answer accuracy on the same 256 development questions. Keep three passages as the default.

| Metric | Three passages | Five passages |
|---|---:|---:|
| Exact matches | 191 (74.61%) | 186 (72.66%) |
| Mean token F1 | 81.54% | 78.84% |
| Questions with complete evidence after all searches | 209 | 214 |
| Follow-up requests | 141 | 135 |

The [paired comparison](../artifacts/beir_generation_rrf40_top5_check.json) found three new exact matches and eight losses. Four of the eight losses still had complete supporting evidence. The nine-source limit affected 45 questions and reduced complete evidence coverage from 215 to 214. These counts do not establish why the answers changed.

Kaggle versions 12, 13 and 14 completed 142, 94 and 20 answers. All 1,694 returned passages matched 1,685 distinct Qdrant sources. The reserved final test remains untouched.

### Where the full-index run missed the reference

The [question-by-question comparison](../artifacts/beir_generation_misses.json) traces all 67 exact-match misses in the default run. Of these, 36 had every annotated supporting sentence in the returned passages and 31 lacked at least one. Seven of the 31 had no follow-up search.

The 31 incomplete cases lacked 35 supporting titles, counting each title once per question. The saved initial rankings show where those titles dropped out.

| Initial search stage | Missing titles |
| --- | ---: |
| Outside both the BM25 and exact dense top 60 | 20 |
| In at least one list but outside the 20 candidates selected by fusion | 11 |
| Among the 20 candidates but outside the three returned passages | 4 |

These counts describe the first search only. The saved follow-ups contain returned passages without intermediate rankings. At least one wider configuration recovered 8 of the 67 misses, including 6 with incomplete evidence in the default run. At least one wider configuration also lost 11 of the 189 default matches. These counts combine two comparisons and do not represent a single configuration's score.

For 28 misses, all three runs returned the same normalized answer with complete annotated evidence. Matching the question ID, question text, reference and answer against the [earlier manual review](../artifacts/generation_development_review.json) identified 20 likely wording or alias differences, two ambiguous cases and two substantive mismatches. Four had no matching review. For example, the year `1941` misses the full date in the reference, while `Widsith` names the poem instead of the requested book. All scores remain unchanged.

The four remaining cases illustrate how wording and ambiguous names affect exact match on this development set.

| Question | Answer and reference | What the passages show |
| --- | --- | --- |
| Boren-McCurdy proposals | David Boren / David Lyle Boren | The proposals passage uses the short name and the biography gives the middle name. Both identify the same senator. |
| Richard Hawley and Catherine | music industry / rock band | The question asks for an industry. The passages describe Hawley as a musician and Catherine as a band. The reference describes only the band. |
| Kniphofia and Baptisia | herbaceous / plant | Both passages mention herbaceous plants. The Kniphofia passage limits that description to some species and hybrids. The answer is more specific than the reference and may overgeneralize. |
| George Marshall and Allan Dwan | George Marshall / Allan Dwan | The question omits Marshall's occupation. The passages give 1880 for the statesman, 1885 for Dwan and 1891 for the director. The annotations select the director, making Dwan the earlier birth. |

Run `.\.venv\Scripts\python.exe scripts\review_beir_misses.py` with the saved development reports and `data/indexes/beir_hotpot_v1/development/initial.json`. The comparison runs offline without Qdrant or a GPU.

### When answers changed despite complete evidence

Six questions switched between an exact match and a miss even though both runs returned every annotated sentence. The [comparison by question](../artifacts/beir_answer_switches.json) counts each question once per pair. A gain means the second run matched the reference and the first missed it.

| Runs compared | Complete in both | Gains | Losses | Different answers, both missed |
| --- | ---: | ---: | ---: | ---: |
| 20/3 to 40/3 | 199 | 1 | 1 | 1 |
| 20/3 to 40/5 | 196 | 1 | 4 | 2 |
| 40/3 to 40/5 | 201 | 1 | 3 | 3 |

The six questions account for 11 changes in exact match across the three pairs. In all 11, the supporting passages had identical titles and text. Every missed answer appeared as a phrase in at least one passage shared by both runs. The check ignores case and whitespace and searches titles and bodies separately. It cannot tell us which source the model used.

Three questions changed wording or specificity, with "nine weeks" versus "nine", "Conservative Party" versus "Conservative", and "Target" versus "Target Corporation". The other three show why phrase matches alone cannot explain a miss.

* On the Marion question, the model returned "city" instead of "state capital". Both supporting passages contained "city".
* The newspaper serves several towns. Both runs had passages giving 17.4 miles for Rawtenstall and 19 mi for Haslingden. The reference picks Haslingden.
* Both runs had one passage identifying Princess Alice as Prince Philip's mother and another identifying Queen Elizabeth II as Prince Andrew's mother. The question asks about Prince Andrew.

Removing newly retrieved passages would still leave the competing phrases in these cases. Keep the existing retrieval settings. The comparison uses saved development results and leaves the scores unchanged. The same `review_beir_misses.py` command above writes both reports.

### What the follow-up searches found

The [follow-up replay](../artifacts/beir_followup_replay.json) covers only the 31 default misses with incomplete evidence. Qwen requested 38 searches across 24 of those questions. Seven questions had no follow-up. The replay reproduced the title, text and order of all 114 saved passage results. The intermediate ranks below come from replay because the original run saved only the three returned passages per follow-up.

| Furthest point reached by each missing title | Initial query only | Including follow-ups |
| --- | ---: | ---: |
| Outside both search lists | 20 | 20 |
| In a search list, outside the fusion pool | 11 | 10 |
| In the fusion pool, outside the top three | 4 | 5 |

Of the 20 titles absent from both initial lists, 15 had at least one follow-up. All 15 stayed outside both lists. The other five belonged to questions with no follow-up. A larger reranking pool alone cannot recover titles absent from both candidate lists for these same queries.

For example, the initial search placed `Greenwich Mean Time` at BM25 rank 19 and outside the dense top 60. The follow-up `Deal Timeball GMT offset` placed it at BM25 rank 22 and dense rank 27. Reciprocal rank fusion moved it to fifth among 20 candidates, but the reranker left it outside the three passages sent to Qwen. This was the only missing title that reached a later stage on follow-up.

To repeat the replay, start the local full Qdrant collection and run `.\.venv\Scripts\python.exe scripts\replay_beir_followups.py`. Keep the original round inputs under `scratch/full-beir/rounds`. The script checks their hashes against the verified default run and stops if any returned passage differs. It runs the local retrieval models without calling Qwen or Kaggle. Development annotations select the cases and score the results. The searches use the original questions and Qwen's saved queries.

### How much missing evidence did the other runs find?

The [saved evidence comparison](../artifacts/beir_evidence_replay.json) found complete support for 10 of the 31 default misses with missing evidence. Five needed only passages from a wider initial search. The other five needed a follow-up query absent from the default run. Two questions in the first group and four in the second had an exact answer in a run with complete support.

This is an upper bound for selecting up to nine passages from the three saved runs. It uses the annotations to identify the required titles and checks each sentence against the passage text. Each of the ten questions already had complete support in at least one run. Combining passages across runs or including results beyond the nine-passage limit recovered no additional questions.

### What if only the initial search changes?

Using the first five passages from a 40-candidate search with the original follow-ups raised complete evidence from 205 to 217 of 256 questions. Five of the 12 gains came on missed answers. The default model had already answered the other seven exactly.

| Initial results and order | Complete | Gained | Lost | Gains on missed answers | Total final prompt tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| Default 20/3 | 205 | 0 | 0 | 0 | 136,675 |
| Replace initial results with 20/4 | 209 | 4 | 0 | 2 | 161,066 |
| Replace initial results with 20/5 | 212 | 7 | 0 | 3 | 185,262 |
| Replace initial results with 40/3 | 208 | 4 | 1 | 2 | 137,249 |
| Replace initial results with 40/5 | 217 | 12 | 0 | 5 | 186,800 |
| Append 40/5 after all default passages | 214 | 9 | 0 | 4 | 187,696 |

Returning five of the original 20 candidates avoids extra reranking. It adds 35.5% more tokens to the final prompts across the development set. Moving from 20/5 to 40/5 adds another 0.8% and gives complete evidence on five more questions overall. It doubles the number of candidates scored for the initial search.

The [prompt comparison](../artifacts/beir_prompt_cost.json) uses the pinned Qwen tokenizer and the answer extractor's chat template. The longest final prompt used 1,466 of 4,096 tokens, leaving room for the full 128-token answer budget. These counts exclude the planner and generated answers.

The replay keeps the first nine distinct titles in order. Replacing the initial results with 40/5 added 15 annotated sentences and lost none. The cap dropped 16 passages across 13 questions. Appending the wider results instead left three of the additional annotated sentences beyond the cap.

Keep the live settings unchanged. A different initial search can change the planner's queries, and the extra passages can affect the answer. This replay held the original queries and follow-up results fixed. It measured coverage without generating new answers.

Run `.\.venv-test\Scripts\python.exe scripts\compare_beir_evidence.py --prompt-cost` to reproduce the table. This requires the three saved reports, round inputs under `scratch/full-beir/rounds`, local index shards, saved pool rankings and cached Qwen tokenizer. The script checks each 20-candidate pool and its top three passages against the default search. It verifies each packet and reconstructs every final passage list. It reuses the raw follow-ups because a title repeated from the original search may matter after that search changes.

Omit `--prompt-cost` to run the original coverage comparison using only the saved runs and development data. This skips the 20/4 and 20/5 trials and token counts.

### Which final prompts already have saved answers?

The [prompt reuse report](../artifacts/beir_prompt_reuse.json) found saved answers for 130 of the 256 prompts in the 40/5 replay and 50 in the 20/5 replay. The two trials share 32 unanswered prompts. Testing both required 300 distinct new extractions with follow-ups held fixed.

| Replay | Matched prompts | Need generation | Default exact on matches | Replay exact on matches | Gains | Losses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 20/4 | 14 | 242 | 9 | 9 | 0 | 0 |
| 20/5 | 50 | 206 | 43 | 42 | 0 | 1 |
| 40/3 | 217 | 39 | 166 | 165 | 1 | 2 |
| 40/5 | 130 | 126 | 106 | 106 | 1 | 1 |
| Append 40/5 | 107 | 149 | 86 | 86 | 1 | 1 |

Each row compares the same questions within that row. Only four of the 130 matches for 40/5 came from questions where the default planner requested a follow-up. For 20/5, only two of 50 did. The matched subsets cannot establish overall accuracy or predict how the planner would respond to new evidence.

The `--prompt-cost` command also writes this report. It verifies the model, adapter, policy and generation settings. For each question it reconstructs the final prompt with the pinned tokenizer and requires identical token IDs, passage order, titles and text. The original runs saved responses and passages, so the comparison relies on reconstructed inputs. The 768 saved responses covered 632 distinct prompts. All 136 repeated prompts agreed on answer and stop reason.

The report groups unanswered prompts by question and input, with a digest and the trials that need each one. Across the five alternatives, 762 missing results reduce to 715 distinct inputs. No new answers were generated.

### Prepare the missing five-passage inputs

Run `.\.venv-test\Scripts\python.exe scripts\compare_beir_evidence.py --prepare-extraction` after `--prompt-cost`. The command rebuilds the replay and stops if the saved inventory differs. It writes a local input file under `scratch/full-beir/extraction/`. The [extraction check](../artifacts/beir_extraction_check.json) records the path and the SHA-256 digests of the packet and inventory.

The packet contains 300 prompts for 206 development questions. Each row includes the question ID, prompt digest, question and ordered passages. Use both the ID and digest to identify a row, since the two trials can give the same question different passages. The trial mapping, reference answers and scores stay outside the packet.

The dry run passes every row through the answer extractor with a scripted response. It checks the input tokens and passage order against the saved digest and verifies that all 128 answer tokens remain available. The 300 prompts used 234,046 input tokens in total. The longest used 1,466. This check runs locally without loading Qwen weights or scoring predictions.

### Resume final extraction

Run `.\.venv-test\Scripts\python.exe scripts\run_beir_extraction.py --scripted --limit 73` for a bounded CPU check. Repeat without `--limit 73` to finish. The limit counts new prompts. A completed run exits before loading the tokenizer or model.

The runner writes `scripted.json` beside the prepared packet. On a machine with the configured Qwen weights, original LoRA adapter and two compatible GPUs, `.\.venv\Scripts\python.exe scripts\run_beir_extraction.py --qwen` runs the final extractor and writes `qwen.json` separately. This step uses the prepared passages without running the planner. It records the extractor's answer and stop reason, including an empty answer if extraction fails to produce one.

Each mode locks its output and replaces the checkpoint after each completed prompt. A restart checks the packet, mode, results digest and ordered question IDs and prompt digests before continuing. If execution stops during a write, the next run repeats the first prompt missing from the last saved checkpoint.

The [scripted restart check](../artifacts/beir_extraction_resume_check.json) interrupted the write for prompt 74 before it replaced the checkpoint. The restart kept 73 results and processed 227. The final file matched the planned restart byte for byte, with 300 distinct prompt keys. A further run processed zero prompts. This verifies local checkpoint recovery.

### Package the extractor for two GPUs

Run `.\.venv-test\Scripts\python.exe scripts\eval_beir_generation.py --package-extraction` after preparing the inputs. The command writes `beir-extraction.ipynb`, `beir-extraction.py` and `manifest.json` under `portable` beside the input file. The notebook and script embed the same checksummed archive. It includes the 300 unanswered prompts, runtime code, configuration and input checksum. Reference answers, scores, earlier checkpoints and model weights stay out of the archive.

The notebook expects a private Kaggle session with two T4 GPUs, access to the pinned Qwen model and the original Gated V2 notebook output attached. It searches `/kaggle/input` for exactly one matching adapter and verifies the weights and configuration before loading. It writes `qwen.json` under `/kaggle/working/beir-extraction-<first 16 package hash characters>/`.

### Restore a checkpoint in a new session

Save the previous session's `qwen.json` before its working directory disappears. Attach that saved output alongside the adapter in the new private session. The notebook checks every attached `qwen.json` under `/kaggle/input` against the prepared prompts and any local progress. It keeps the longest checkpoint whose overlapping answers and stop reasons agree. A different packet, a damaged file or a conflicting result stops the import before it changes the local checkpoint. Unsaved results cannot be recovered.

To bring a downloaded checkpoint back into the local project without starting inference, run the following command from the repository root. Replace the example path with the downloaded file. Repeat `--resume-from` to compare multiple files.

```powershell
.\.venv-test\Scripts\python.exe scripts\run_beir_extraction.py --qwen --resume-from C:\path\to\qwen.json --import-only
```

The [portable recovery check](../artifacts/beir_extraction_package_check.json) used three isolated local directories. The first saved 73 scripted answers. The second imported those 73, processed the remaining 227 and retained all 300 when given the older file again. The third imported the complete checkpoint without starting inference. The final output matched the original scripted run byte for byte. This check used the cached tokenizer and no GPU.

### Score the two five-passage trials

Run `.\.venv-test\Scripts\python.exe scripts\compare_beir_evidence.py --score-extraction`. The command reconstructs the trial prompts, verifies the saved answer inventory and checks the prepared packet. It looks for `qwen.json` beside the packet. Until all 300 prompts have results, it reports progress without writing scores. The scripted checkpoint cannot supply predictions.

For a complete run, the scorer joins each answer by question ID and prompt digest. It reuses 50 saved answers for 20/5 and 130 for 40/5. It counts each of the 32 shared new answers once in each trial. Empty answers stay in the denominator.

The output file `artifacts/beir_extraction_scores.json` records exact match and mean token F1 for all 256 questions, plus the source of each answer. Each paired comparison reports how many questions only A or only B answered exactly. The change in exact matches is B minus A. These scores measure final extraction with the original follow-ups held fixed. A live planner could choose different follow-ups.

### Five-passage results with fixed follow-ups

[Private Kaggle version 1](https://www.kaggle.com/code/akshitad23/beir-qwen-five-passage-extraction?scriptVersionId=385144924) completed all 300 new Qwen extractions in 1,170.1 seconds on two T4 GPUs. The local scorer verified the checkpoint and combined the predictions with saved answers for all 256 development questions.

| Initial candidates | Initial passages | Exact matches | Mean token F1 |
|---:|---:|---:|---:|
| 20 | 3 | 189 (73.83%) | 80.11% |
| 20 | 5 | 188 (73.44%) | 80.20% |
| 40 | 5 | 188 (73.44%) | 79.89% |

[Paired scores](../artifacts/beir_extraction_scores.json) show that each five-passage trial gained three exact matches and lost four compared with the default. Keep three passages. This replay reused the default follow-up searches, so it only measures how changing the initial evidence affected final extraction.

### Does adding the original question help follow-up retrieval?

Keep the existing follow-up queries. In a [paired retrieval comparison](../artifacts/beir_combined_queries.json), appending the original question gained complete evidence for three questions and lost it for two. Across the 119 questions with follow-ups, the change returned 131 fewer new titles and missed one more annotated sentence overall.

| Measure | Follow-up alone | Follow-up plus original question |
| --- | ---: | ---: |
| Questions with complete evidence among the 119 with follow-ups | 90 | 91 |
| Questions with complete evidence across all 256 | 205 | 206 |
| Missing supporting sentences among the 119 | 43 | 44 |
| New titles beyond the initial three, summed per question | 313 | 182 |
| Questions where follow-ups added no new titles | 5 | 17 |

For the Green Hornet question, the combined search added the Bruce Lee article where the original follow-up had added a radio series. For the Ted Sutton question, the original follow-up found the film `Signs`. The combined search added only `American Psycho 2`.

The comparison used all 144 saved follow-ups. BM25 and dense search received the follow-up text, a newline and the original question. The first three passages, reranker input, candidate count and nine-passage limit stayed fixed. Each of the 432 returned passages matched the local source shards. The 137 questions without follow-ups retained their original passages. Qwen did not generate new answers or revise its second queries, so this comparison measures evidence coverage only.

To repeat the comparison, use the same local collection and round inputs as the replay above and run `.\.venv\Scripts\python.exe scripts\replay_beir_followups.py --compare-queries`.

### Does replacing repeated titles recover missing evidence?

Keep the existing selection rule. In the [development replay](../artifacts/beir_unseen_followups.json), replacing repeated titles added 119 passages across 70 questions. None contained a missing annotated sentence. The same 205 of 256 questions had complete evidence under both rules.

| Measure | Original selection | Skip previously seen titles |
| --- | ---: | ---: |
| New titles beyond the initial three, summed per question | 313 | 432 |
| Questions with complete evidence among the 119 with follow-ups | 90 | 90 |
| Missing supporting sentences among the 119 | 43 | 43 |

The replay kept all 144 saved follow-up queries and the nine-passage limit. For 82 searches with repeats, it rebuilt the 20-candidate pool and verified that the top three reranked results matched the saved titles, text and order. It then took the first three titles absent from earlier results for that question. A second follow-up also skipped any titles added by the first. The other 62 searches reused the saved results. All 432 selected passages matched the local source shards. Every question retained all its original evidence.

To repeat the experiment, run `.\.venv\Scripts\python.exe scripts\replay_beir_followups.py --skip-seen` with the full local Qdrant collection and saved round inputs. The experiment measures retrieval with fixed queries. It does not measure how extra passages would change Qwen's answers or follow-up choices.

### Checking candidate answers against retrieved passages

An [offline review](../artifacts/beir_answer_review.json) tested two changes after generation. One expands an initial or a stated alias using the opening of a matching biography. The other follows a quoted work title from a passage about the question's subject to a second passage that names a single credit for the requested role. Each proposal records its sources and preserves the original answer.

| Reranked candidates / returned passages | Original exact matches | Candidate exact matches | Original token F1 | Candidate token F1 |
| --- | ---: | ---: | ---: | ---: |
| 20 / 3 | 189 | 192 | 80.11% | 81.02% |
| 40 / 3 | 191 | 193 | 81.54% | 82.06% |
| 40 / 5 | 186 | 188 | 78.84% | 79.36% |

In the default run, three of four proposals matched the reference. All three had complete annotated evidence. Two were name changes, from El-P to Jaime Meline and from Sarah J. Maas to Sarah Janet Maas. One corrected a factual error. The passage about Jake David Shapiro names “Battlefield Earth”, whose film article credits Roger Christian. The original answer, Frank Oz, directed a different retrieved film. The fourth proposal expanded Clark Gregg's name but still identified the wrong actor.

No previously exact answer lost its match. All runs used the same 256 development questions, and the rules were written after reviewing those questions. This is an exploratory comparison of saved answers. It provides no independent estimate of performance on new questions. The live API continues to return Qwen's original answer.

Run `.\.venv-test\Scripts\python.exe scripts\eval_answer_review.py` in the [CPU environment](qdrant-migration.md#windows-cpu-tests). The script checks the saved reports and development split, scores both answers using the same metrics and writes the comparison separately. It needs neither Qdrant nor Kaggle.

### Can the rules overwrite correct answers?

Keep both rules out of live generation. The [regression check](../artifacts/beir_answer_stress_check.json) found that they broke 369 exact matches on 90,179 questions outside the development set. The check supplied the reference as an already-correct input to each question. It used the first nine passages from each public HotpotQA training example. It did not run Qwen, so these counts measure the risk of rewriting a correct answer. They cannot estimate a change in model accuracy.

| Rule | Exact matches lost | What went wrong |
| --- | ---: | --- |
| Expand a name | 340 | A full name can identify the same person but differ from the reference. |
| Follow a linked credit | 29 | In 25 cases the rule took the credit from a work outside the annotated supporting titles. In 20 of those cases all supporting titles were available. |

For example, a question about “Taken 2” already had the correct answer, Olivier Megaton. The rule followed a mention of “Taken” in Maggie Grace's biography and selected Pierre Morel, who directed the original film.

A separate check used each passage title as a possible input before comparing it with the reference. Of 5,952 proposed name expansions, only the shorter title matched in 341 cases and only the expansion matched in 145. The credit rule proposed 223 distinct question and credit pairs. Of those, 194 matched. These counts describe possible edits to title inputs, so they are separate from the correct-answer check.

Run `.\.venv-test\Scripts\python.exe scripts\check_answer_review.py` with the original local training shards. The script verifies the source files, excludes development and reserved IDs, and removes duplicate normalized questions. The public training examples may overlap prior model training. The reserved final test remains unused.

### Do stricter credit checks help?

Neither check makes automatic edits reliable. The [credit comparison](../artifacts/beir_credit_checks.json) replays the same 223 suggestions after verifying the full saved stress test. We had already reviewed errors from this set, so the results are diagnostic.

| Check | Matches kept | Mismatches kept | Matches blocked | Mismatches blocked |
| --- | ---: | ---: | ---: | ---: |
| Original rule | 194 | 29 | 0 | 0 |
| Quoted title | 12 | 1 | 182 | 28 |
| Single credit | 103 | 16 | 91 | 13 |
| Both | 6 | 1 | 188 | 28 |

The title check requires one distinct double-quoted title in the question and one matching passage title after removing a trailing parenthetical qualifier. The credit check requires a single mention of the requested role in the work passage. It accepts a name followed by a period or a transition to the cast using “starring” or “featuring”. This blocked a suggestion that named only the first of three creators of *Glee*.

Both checks still accepted Robert Mulligan for a question that mentioned *To Kill a Mockingbird* to identify an actor. The question asked who directed a different film from 1951. The reference was Raoul Walsh. Requiring an explicit title also blocked the useful Roger Christian correction in the saved 20/3 development run because the question omitted the film title.

Run `.\.venv-test\Scripts\python.exe scripts\check_answer_review.py --check-credits` to reproduce the table. This leaves the baseline and live answers unchanged.

## Run on a compatible machine

Restore the adapter under `checkpoints/original-sft128`, or set `adapter_dir` in `configs/generation.hotpot.yaml` to its location. Prepare the retrieval index first, then run:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-generation.txt
.\.venv\Scripts\python.exe scripts\serve_retrieval_api.py --generation-config configs/generation.hotpot.yaml
```

Inspect `/v1/generation` for readiness and blockers. Submit `{"question": "..."}` to `/v1/answer`. A response contains the short answer, follow-up search queries, stop reason, source IDs and URLs, and model and pipeline fingerprints. It excludes the planner's reasoning text.

Returned sources are retrieved evidence. They do not establish that every passage supports the answer. The model's existing planner-answer fallback remains in place when the extractor emits no answer. An empty result sets `abstained: true`; no additional answerability classifier is implied.

Generation and retrieval share one inference lock and clear query caches after each request. Overlapping model work receives `429`; health and source requests can still run. The browser waits up to 180 seconds for an answer, and a timeout does not cancel server inference.

## Verification boundary

CPU tests use scripted model turns to check rollout, adapter switching, retrieval, evidence verification and failure handling. The browser fixture uses synthetic answers. The live checks use the original model and adapter on two Kaggle T4 GPUs with retrieval on the laptop.

In the in-app browser, the Aixam question took 21.05 seconds. Qwen searched for Polaris Industries headquarters and returned “Roseau, Minnesota, USA” with six retrieved passages. The Aixam and Polaris Industries source dialogs confirmed both links in the answer. At 390 pixels, the Oberoi question returned “Delhi” in 7.13 seconds with three passages. Both examples match the development references. These are individual observations, not an accuracy or latency benchmark.
