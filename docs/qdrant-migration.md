# HotpotQA Qdrant migration

The local retrieval milestone stores 20,855 passages in persistent Qdrant and connects it to the upgraded and adapter-gated evaluation runners. BM25 retrieves 60 candidates, BGE retrieves 60, explicit RRF with constant 60 selects 20, and the existing cross-encoder selects three passages. Both initial and follow-up searches use this pipeline.

This is a reconstructed development baseline with 256 questions from the pinned public HotpotQA training split. The original customized development bundle and training exclusion list were unavailable. These results measure backend agreement; they do not reproduce the historical answer scores in the README. The committed 300-question and 500-question ID files remain unchanged and excluded from reconstruction.

## Setup on Windows

Run commands from the repository root. The checked configuration uses an NVIDIA GPU for BGE and the cross-encoder. It does not load the 9B generator. The implementation was exercised on Python 3.12.10, a 6 GB RTX 3050 Laptop GPU, and Docker Desktop.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
.\.venv\Scripts\python.exe -m pip install -r requirements-qdrant.txt
docker compose up -d
Invoke-RestMethod http://127.0.0.1:6333/readyz
```

The existing local environment reuses the installed CUDA PyTorch through `--system-site-packages`. A fresh environment avoids unrelated inherited package conflicts. The observed conflicts are recorded in `artifacts/qdrant_migration_environment.json`; a clean installation of the entire historical training stack was not verified.

The server is pinned to Qdrant 1.20.3 and the Python client to 1.20.0. Compose exposes HTTP only on `127.0.0.1:6333` and uses a Docker volume for storage. This configuration is for local development. It does not configure a public deployment, authentication, or TLS.

### Windows startup check

The Windows requirements pin PyArrow 26.0.1. With 24.0.0 inherited from system Python, Windows repeatedly logged an `arrow.dll` access violation during model imports. The service could still report ready. The retrieval models load pandas indirectly through Transformers and scikit-learn, and pandas imports PyArrow when available.

For an existing checkout, rerun the requirements install above. Check which copy the project uses with `.\.venv\Scripts\python.exe -c "import pyarrow as pa; print(pa.__version__, pa.__file__)"`.

On 16 December 2026, three fresh processes using the project's Windows environment completed the retrieval imports and threaded Parquet round trips without an Arrow error in the Windows Application log. The full index started in 35 seconds. Initial and follow-up searches reproduced all six saved passage results and four distinct source records. Some full test runs still stopped with access violations at different points. The cause of those failures remains unconfirmed.

## Build and verify the index

```powershell
.\.venv\Scripts\python.exe scripts\prepare_hotpot_migration.py
.\.venv\Scripts\python.exe scripts\index_hotpot_qdrant.py
.\.venv\Scripts\python.exe scripts\eval_qdrant_migration.py --rerank
```

The configuration is in `configs/qdrant.hotpot.yaml`. Preparation downloads the two training Parquet shards at revision `1908d6afbbead072334abe2965f91bd2709910ab`. It selects the first 256 eligible source-order questions, keeps their complete original contexts, and fills the remaining corpus with first-seen titles. It rejects conflicting development contexts and counts fill conflicts. Every selected support sentence remains in the source corpus, before the existing passage cropping step.

Generated source data is under `data/raw/hotpotqa`, the snapshot under `data/processed/hotpot_qdrant_v1`, and the index under `data/indexes/hotpot_qdrant_v1`. These paths are ignored by Git. The snapshot records source, corpus, question, and reserved-split checksums.

Indexing crops passage bodies to 256 tokens with the pinned Qwen3.5 tokenizer, then encodes `title + newline + cropped text` with pinned BGE-small. It uses CLS pooling, FP32 normalization, and FP16 rounding before exporting FP32 vectors. Queries retain the existing instruction prefix and 128-token limit. The document and query recipes are part of the index fingerprint.

Qdrant uses dot-product distance over those exact exports. Cosine distance would renormalize the rounded vectors and change the numerical comparison. The reference benchmark uses FP32 dot products over the same exports; it does not claim bitwise identity with the old GPU FP16 matrix multiplication.

Each external title maps to a deterministic UUID. This first migration requires unique titles and `doc_id == title`, as the existing HotpotQA pipeline does. General uploaded document chunks need a separate source and chunk ID design.

Imports validate shapes and finite vectors, upsert stable IDs in batches, read back every payload and vector, and verify the complete point-ID set. Collection metadata identifies the fingerprint and remains unready until verification succeeds. Retrying an interrupted import checks actual stored points and resumes without duplicates. Existing collections with another fingerprint or schema are rejected. No script deletes a collection automatically.

Keep imports exclusive to this immutable snapshot. Stop serving an index before repairing it. For changed data or models, choose new snapshot and index directories, build a new collection, verify it, then switch consumers. Concurrent writers and live collection swaps are outside this milestone.

## Query passages

```powershell
.\.venv\Scripts\python.exe scripts\query_hotpot_qdrant.py "The Oberoi family is part of a hotel company that has a head office in what city?"
.\.venv\Scripts\python.exe scripts\query_hotpot_qdrant.py "The Oberoi Group" --question "The Oberoi family is part of a hotel company that has a head office in what city?"
```

The command returns three source passages as JSON. It runs retrieval and reranking. It does not generate an answer. Questions outside this subset can return incomplete or irrelevant evidence; there is no answerability or abstention layer yet.

To select Qdrant in an existing generator evaluation configuration, retain its existing model, prompt, and reranker settings and add:

```yaml
dense_backend: qdrant
qdrant:
  url: http://127.0.0.1:6333
  index_dir: data/indexes/hotpot_qdrant_v1
  device: cuda:0
  exact: false
  hnsw_ef: 128
```

Run the evaluation from the repository root. The factory checks the full BM25 source corpus, cropped corpus, model IDs, tokenizer revision, and passage limit against the prepared artifact. Missing collections, service failures, and mismatches raise errors. They do not silently select another backend. Omitting `dense_backend`, or setting it to `memory`, preserves the original retriever.

## Measured results

The machine-readable reports are `artifacts/qdrant_migration_retrieval.json`, `artifacts/qdrant_migration_latency.json`, `artifacts/qdrant_migration_storage.json`, and `artifacts/qdrant_migration_environment.json`.

| Check | Result |
| --- | ---: |
| Corpus / development questions | 20,855 / 256 |
| Exact search within score tolerance | 256 / 256 |
| Maximum exact score error | 0.0000001792 |
| Approximate recall at 60 against the vector reference | 99.91% |
| Mean support-title recall after reranking to three | 87.89% for both backends |
| Both support titles found after reranking to three | 76.95% for both backends |
| Identical reranked top-three lists | 255 / 256 |
| Payloads and vectors verified after restore and restart | 20,855 |

The small ordering difference after approximate retrieval did not change aggregate support metrics. Scores within the configured tolerance can change tie order across repeated exact searches. The report records any exact ordering differences rather than requiring bitwise equality.

Latency is measured separately for NumPy, Qdrant exact search, and Qdrant approximate search, excluding query encoding and reranking. The benchmark uses a high-resolution clock, serial local HTTP requests, four NumPy threads, and source identity checks. A separate repeat without reranking produced these observations:

| Backend | Median | 95th percentile |
| --- | ---: | ---: |
| Local NumPy reference | 1.98 ms | 3.02 ms |
| Qdrant exact over HTTP | 24.36 ms | 30.45 ms |
| Qdrant approximate over HTTP | 16.46 ms | 31.88 ms |

A 20,855-passage NumPy scan is already small. Qdrant is slower in this local measurement; the migration establishes persistence and index management. Qdrant reports 20,480 indexed vectors; small remaining segments can still use exact scans. Vector queries request only titles and body checksums, rather than full passage payloads.

The first crop-and-embedding export took about 95 seconds and the initial import about 12 seconds. These initial observations preceded the final additional verification pass. The vector file is about 32 MB. Memory and collection storage in the environment report are point-in-time observations, not peak measurements, and process memory includes the retained restore collection.

## Backup, restore, and rollback

```powershell
.\.venv\Scripts\python.exe scripts\verify_qdrant_storage.py --restart
```

This command verifies the original collection, downloads a server snapshot under the ignored index directory, restores it into a separate checksum-named collection, and compares all payloads and vectors. `--restart` restarts this Compose project's Qdrant service, waits for readiness, then repeats the full verification and exact search probes. The restored collection is retained for inspection.

To restore a saved local snapshot using the same artifact manifest:

```powershell
.\.venv\Scripts\python.exe scripts\verify_qdrant_storage.py --snapshot "data\indexes\hotpot_qdrant_v1\backups\YOUR_SNAPSHOT.snapshot"
```

Snapshot recovery requires the matching documents, vector export, and manifest. Preserve the whole index directory together with the source snapshot. Keep an independent copy of backups outside the Docker volume before relying on them for disaster recovery.

For rollback, set `dense_backend: memory` in the evaluation configuration. `docker compose stop` stops the service while retaining its volume. A corpus or model change requires a new index, rather than overwriting the current artifact.

## Windows CPU tests

Keep the CUDA serving environment in `.venv`. The full suite intermittently stopped with access violations when it inherited system packages. The separate CPU environment uses Python 3.12 and the Windows PyPI build of PyTorch. Create it once without `--system-site-packages`.

```powershell
python -m venv .venv-test
.\.venv-test\Scripts\python.exe -m pip install --only-binary=:all: -r requirements-test.txt
.\.venv-test\Scripts\python.exe -m pip check
```

Run the suite from the project root in a dedicated PowerShell session. The offline settings apply to that session. The CPU fixtures exercise local model updates and retrieval logic. They do not establish GPU training performance.

```powershell
$env:HF_HUB_OFFLINE='1'
$env:WANDB_MODE='offline'
$env:TOKENIZERS_PARALLELISM='false'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
$env:CUDA_VISIBLE_DEVICES='-1'
.\.venv-test\Scripts\python.exe -m pytest tests -q
```

On 16 December 2026 the isolated environment passed the original 322 tests. After three answer-review tests were added, three fresh processes each passed all 325 tests with 13 warnings and no skips. The runs took 30.63, 31.22 and 30.92 seconds. The environment isolates the failure without identifying which inherited package or native library caused it.

The [local search interface](retrieval-api.md) supports the small collection and the full BEIR index. The [generation runtime guide](generation-runtime.md) covers the optional private Kaggle connection, the saved Qwen evaluations and the offline answer review. The reserved final test remains unused.

The live [task tracker](https://chatgpt.com/space/page_9374f2e395dc819186bf4bb1181a3a80) records completed and deferred work. Development uses `akshita`; commits and pushes require the user's explicit instruction.

## Prepare the full BEIR corpus

Run these commands after preparing the reconstructed development snapshot. Both work with Docker stopped.

```powershell
.\.venv\Scripts\python.exe scripts/prepare_beir_hotpot.py
.\.venv\Scripts\python.exe scripts/export_beir_embeddings.py --limit-shards 2
```

Preparation downloads only the [pinned BEIR corpus](https://huggingface.co/datasets/BeIR/hotpotqa/tree/a7e8bab212f5a89f9be1bc9b654aa6dfa317f32b/corpus). It checks the Parquet checksum, title uniqueness, row count and supporting sentences. The raw file retains all 5,233,329 rows. The export excludes 94 blank bodies and records their IDs and titles in `data/processed/beir_hotpot_v1/corpus.meta.json`. The remaining 5,233,235 passages keep source order and use the title as the document ID. Preparation leaves evaluation splits and the smaller index untouched.

The [preparation record](../artifacts/beir_hotpot_preparation.json) covers a full readback of the JSONL file and a crop check on all 510 supporting titles. The source includes all 626 annotated sentences. The original 256-token crop retains 625. In both corpora it cuts off sentence index 7 of `R Adams Cowley`, which links the inventor to Eisenhower's pacemaker.

The second command processes the first two 4,096-passage shards under `data/indexes/beir_hotpot_v1`. It reuses the pinned Qwen tokenizer and BGE encoder. On the RTX 3050, the first 8,192 passages took 24.6 seconds after source checks. A second run reused every vector. The full FP32 vector data requires 7.49 GiB before document text, BM25, Qdrant storage and index overhead.

## Build and evaluate the full index

```powershell
.\.venv\Scripts\python.exe scripts/export_beir_embeddings.py
.\.venv\Scripts\python.exe scripts/build_beir_bm25.py
docker compose up -d qdrant
.\.venv\Scripts\python.exe scripts/import_beir_qdrant.py
.\.venv\Scripts\python.exe scripts/eval_beir_retrieval.py
```

The exporter checks the source, settings and saved shards before resuming. It publishes `catalog.json` only when all 1,278 shards pass verification. BM25 uses uncropped text, the original tokenizer, and corpus-wide document frequencies. Its file-backed term counts avoid retaining every token list in RAM. The [index report](../artifacts/beir_index_check.json) records 2,220,584 terms, 177,139,505 postings and 5,233,235 verified Qdrant points.

The importer uses a separate collection with disk-backed vectors and graph. To overlap import with encoding, add `--follow` after the exporter creates `run.json`. The importer waits for each new shard and checks every returned UUID, vector, title, passage and row position. It requires an exact point count and matching catalog before marking the collection ready. After an interruption, rerun the same command. A ready collection only accepts verification.

The evaluator checks 256 development questions against every shard. It compares exact and approximate Qdrant searches to FP32 dot products, then fuses the exact top 60 and BM25 top 60. The cross-encoder reranks 20 passages and returns three. The script verifies those passages against the local shards and saves individual rows under `data/indexes/beir_hotpot_v1/development`. The web app still uses the smaller collection.

### Development retrieval results

The [full evaluation](../artifacts/beir_retrieval_development.json) verified all 768 returned passages. Initial retrieval found every supporting title for 147 of 256 questions, down from 197 in the [smaller evaluation](../artifacts/generation_development_review.json). The smaller corpus was assembled around these questions. Both runs use the same reconstructed development questions, with whitespace trimmed as in the API.

| Stage | Mean supporting title recall | Questions with all supporting titles |
| --- | ---: | ---: |
| BM25, 60 results | 74.80% | 138 |
| Exact dense, 60 results | 83.98% | 182 |
| Fused, 20 results | 80.86% | 164 |
| Reranked, 3 results | 76.95% | 147 |

Run `scripts/check_beir_ann.py` after the exact benchmark to compare approximate searches with the same FP32 reference. In the [HNSW comparison](../artifacts/beir_ann_check.json), mean overlap with the exact top 60 was 95.39% at `hnsw_ef=128`, 97.50% at 256 and 98.82% at 512. Only 512 cleared the 98% target. Its median dense lookup took 34.8 ms, compared with 193.0 ms for exact search. These times exclude encoding, fusion and reranking. They describe this laptop and its cache state. The comparison leaves the small index settings intact.

### Concurrent keyword and vector search

The full-index API runs BM25 in one worker while the request thread encodes the query and searches Qdrant. Both searches must finish before fusion. If either fails, the request waits for the worker to exit and returns an error. Evaluations that supply dense rankings still run BM25 on the calling thread.

The [development replay](../artifacts/beir_search_overlap.json) ran BM25 over 5,233,235 documents and reused the saved exact dense results and reranker order. All 256 questions kept the same 60 keyword hits and 20 merged candidates in the same order. All 768 returned passages matched the local shards.

Median BM25 search time was 92.9 ms, excluding worker startup and sorting. The earlier exact Qdrant lookup took 193.0 ms at the median.

With the local Qdrant collection running, use `python scripts/check_beir_overlap.py` to repeat the [live comparison](../artifacts/beir_search_overlap_live.json). It warms both paths and runs each of the 256 development questions twice, alternating which path goes first. Both paths produced the same ordered keyword hits, merged candidates and passages for every question. All 768 passages matched the saved development run.

| Initial retrieval | Serial median | Concurrent median | Concurrent faster |
| --- | ---: | ---: | ---: |
| All pairs | 787.0 ms | 692.1 ms | 166 of 256 |
| Serial first | 854.8 ms | 624.3 ms | 128 of 128 |
| Concurrent first | 721.2 ms | 740.8 ms | 38 of 128 |

The overall median fell by 12.1% and the 95th percentile fell from 1,045.7 to 898.6 ms. Both paths were faster on the second lookup of a question. The 12.1% figure describes this alternating benchmark on this laptop. A first request can see a different result. Timings include query encoding, exact Qdrant search, BM25, reranking and source checks. They exclude HTTP and answer generation.

Run `python scripts/check_beir_overlap.py --two-pass` to leave 255 other searches between visits to each question. The [two-pass comparison](../artifacts/beir_search_overlap_two_pass.json) switched paths on the second visit. Concurrent retrieval was faster on 211 of 256 questions. Its median fell by 11.4%, from 836.2 to 741.2 ms. The 95th percentile fell from 1,117.6 to 934.5 ms.

Concurrent retrieval had a lower median in both groups. The reduction was 4.2% when concurrent retrieval ran first and 18.8% when it ran second. The result shows a benefit without immediate repeats, though cache state and run order can still affect timings. Both paths agreed on all 256 keyword rankings and merged candidate lists. All 768 returned passages matched the saved baseline.

### Group initial passages by length

Run `python scripts/serve_retrieval_api.py --full-beir --group-initial-by-length` to group the 20 initial candidates by character count before scoring batches of eight. The service restores the original candidate order before breaking score ties. Follow-up searches keep their original batches.

If the raw scores at ranks 1 and 2, 2 and 3, or 3 and 4 differ by at most 0.1, the service rescores the original batches containing those candidates. It also includes any other candidates within 0.1 of third place. Each retry preserves the original batch boundaries and replaces only the scores from those batches. The option changes the pipeline fingerprint and exposes `group_initial_by_length`, `grouping_gap` and `selective_fallback` at `/v1/corpus`.

Run `python scripts/check_beir_selective.py` with the local Qdrant index, pinned training files and previous `beir_padding_guard.json` report. The [selective fallback comparison](../artifacts/beir_padding_selective.json) replayed all 112 questions that triggered a retry. Median reranking time fell from 391.2 to 291.2 ms. All 112 ordered top-three lists matched the original rankings.

#### Compare default and selective retrieval

Run `python scripts/check_beir_selective_live.py --prepare` to verify the training files and [sample](../artifacts/beir_selective_sample.json) without loading the models. With local Qdrant and the full index ready, omit `--prepare` to run the [benchmark](../scripts/check_beir_selective_live.py). It alternates which mode runs first and switches modes on the second pass through each block of 128 questions. The timer includes retrieval and source checks and excludes HTTP and answer generation.

Rerun the command after an interruption. It verifies completed blocks under `scratch/full-beir/selective-live` and repeats any unfinished block. The completed run writes `artifacts/beir_selective_live.json`. The earlier `--padding` comparison below tests grouping without the selective fallback.

#### Earlier fallback that rescored all 20 candidates

Run `python scripts/check_beir_padding_guard.py` to reproduce the full fallback. The benchmark uses the same 20 candidates for each mode and alternates which mode runs first. It times reranking, including any second scoring pass. It verifies the selected sources outside the timer.

The [768-question comparison](../artifacts/beir_padding_guard.json) matched the original top three in order on all questions. The fallback ran 112 times. Median reranking time fell from 231.4 to 196.6 ms, while the 95th percentile rose from 298.6 to 433.9 ms. See the [decision and sample breakdown](implementation-history.md#21-december-2026-rescore-close-rankings-in-the-original-batches).

#### Earlier experiments without the fallback

The [GPU benchmark](../artifacts/beir_rerank_padding.json) replayed 256 saved development pools twice, switching batch order on the second pass. Grouping reduced padded input from 953,588 to 733,144 tokens. Median reranking time fell from 217.6 to 171.7 ms (21.1%). The 95th percentile fell from 287.0 to 233.5 ms. Grouping was faster on 255 questions.

All 768 selected passages matched the baseline in order. FP16 scores changed for 2,463 of 5,120 candidates, with a maximum absolute change of 0.0615. Close rankings on other questions could change, so grouping remains optional. Run `python scripts/check_beir_padding.py` to repeat the comparison. It measures tokenization and reranking only, excluding search, source verification and answer generation.

With the full index ready and Qdrant running, use `python scripts/check_beir_overlap.py --padding` to compare both batch orders in the live retrieval service. Each mode uses concurrent keyword and exact vector search. The command writes the [summary and all 256 timing pairs](../artifacts/beir_search_overlap_padding.json). The median fell from 578.5 to 528.9 ms, but the advantage depended on which mode ran first. See the [run-order breakdown](implementation-history.md#20-december-does-faster-reranking-make-the-whole-search-faster) for the decision to keep grouping optional.

Run `python scripts/check_beir_overlap.py --padding --reverse` to swap which mode each question sees first. The [reversed comparison](../artifacts/beir_search_overlap_padding_reverse.json) writes a separate file. Match the two reports by question ID and average each mode's two timings per question to balance the order. The median of those averages fell from 571.8 to 528.1 ms. Both runs reproduced the saved top three for every question.

Run `python scripts/check_beir_padding_sample.py` with the same full index and pinned HotpotQA training files to check selection on 512 other questions. The [validation report](../artifacts/beir_padding_validation.json) records score gaps between ranks three and four for both modes. Grouping changed the third passage on three questions. The [case review](implementation-history.md#21-december-2026-does-grouping-change-which-passages-reach-qwen) explains why the default stays unchanged.

### Local evidence verification time

The shard reader now opens each document and vector file once. It checks the SHA-256 digest and decodes those same bytes. Each request still checks the manifest, document order, vector dimensions and values. A later edit to either file fails verification.

The [paired CPU benchmark](../artifacts/beir_shard_latency.json) replayed the first three passages from each of the 256 saved development searches. It alternated which reader ran first. The new reader was faster on 247 searches. Both readers returned identical documents, vector arrays and fingerprints in all 750 shard comparisons across 480 distinct shards.

| Local verification per search | Previous reader | Single-read version |
| --- | ---: | ---: |
| Median | 80.9 ms | 66.5 ms |
| 95th percentile | 100.5 ms | 81.1 ms |

These times cover the local checks on 768 passages. They exclude query encoding, search, reranking and answer generation.

## Candidate pools on the full corpus

Run `python scripts/check_beir_pools.py` after the exact benchmark. It reads the saved BM25 and dense rankings, verifies the local shards and runs the pinned cross-encoder without starting Qdrant. It checks that all 256 baseline results reproduce the same three passages in the same order.

The [pool comparison](../artifacts/beir_pool_check.json) counts questions where the first search returned every annotated supporting sentence. Each question and passage pair is scored once. The trials reuse those scores and preserve each pool's order for ties.

| Candidates sent to the reranker | Mean count | Complete evidence in 3 passages | Complete evidence in 5 passages |
| --- | ---: | ---: | ---: |
| Original reciprocal rank fusion | 20 | 147 | 161 |
| Dense search alone | 20 | 145 | 160 |
| Reciprocal rank fusion | 40 | 153 | 170 |
| Original 20 plus the top 20 dense hits, deduplicated | 28.83 | 152 | 168 |

With the existing three-passage limit, reranking 40 fused candidates recovered evidence for nine questions and lost it for three. Returning five passages from that pool recovered evidence for 23 questions and retained all 147 original successes. The table covers initial retrieval only. The [Qwen comparison](generation-runtime.md#compare-40-rerank-candidates) kept three passages per search and improved exact matches from 189 to 191. With 40 candidates, [returning five passages per search](generation-runtime.md#compare-three-and-five-passages-per-search) reduced exact matches from 191 to 186.

The [live Qdrant run](../artifacts/beir_retrieval_development_rrf40.json) with `--rerank-candidates 40` verified all 768 returned passages against the local shards. The [paired comparison](../artifacts/beir_rrf40_check.json) matched the replay's three titles in order on all 256 questions. Two dense rankings differed from the original run. Median fusion and reranking time rose from 358 to 576 ms on this laptop. The experiment used exact search. The separate approximate search check at `hnsw_ef=128` still fell short of the 98% recall target.

## References

- [Pinned HotpotQA source](https://huggingface.co/datasets/hotpotqa/hotpot_qa/tree/1908d6afbbead072334abe2965f91bd2709910ab/distractor)
- [BGE model and query instruction](https://huggingface.co/BAAI/bge-small-en-v1.5)
- [Qdrant search parameters](https://qdrant.tech/documentation/search/)
- [Qdrant snapshot documentation](https://qdrant.tech/documentation/database-tutorials/create-snapshot/)
