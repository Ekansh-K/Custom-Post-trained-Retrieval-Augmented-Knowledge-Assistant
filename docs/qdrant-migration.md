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

## Tests and remaining work

The full suite passed 223 tests with optional training dependencies installed and CUDA hidden for CPU fixtures. Targeted retrieval tests also passed with CUDA available. One existing training fixture does not implement the GPU action-scoring interface; the full CPU test run does not certify GPU training.

```powershell
.\.venv\Scripts\python.exe -m pip install pytest==9.2.0 peft==0.18.1 trl==0.26.2 accelerate==1.12.0
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
$env:CUDA_VISIBLE_DEVICES='-1'
.\.venv\Scripts\python.exe -m pytest -q
Remove-Item Env:CUDA_VISIBLE_DEVICES
Remove-Item Env:PYTEST_DISABLE_PLUGIN_AUTOLOAD
```

Original Qwen3.5-9B generation completed three reconstructed development smoke questions on Kaggle with the verified Gated V2 adapter and two T4 GPUs. All answer requests and source comparisons passed; two answers matched the gold text exactly. See the [generation runtime guide](generation-runtime.md) for the saved results and limits. The laptop has no compatible local generation runtime, and its UI has no live connection to Kaggle. The [local retrieval API and search interface](retrieval-api.md) remain available independently. The historical 5.23-million-document path, larger corpus ingestion, domain data, uploads, deployment, and production operations remain later milestones. No historical final test was used to tune this migration.

The live [task tracker](https://chatgpt.com/space/page_9374f2e395dc819186bf4bb1181a3a80) records completed and deferred work. Development uses `akshita`; commits and pushes require the user's explicit instruction.

## References

- [Pinned HotpotQA source](https://huggingface.co/datasets/hotpotqa/hotpot_qa/tree/1908d6afbbead072334abe2965f91bd2709910ab/distractor)
- [BGE model and query instruction](https://huggingface.co/BAAI/bge-small-en-v1.5)
- [Qdrant search parameters](https://qdrant.tech/documentation/search/)
- [Qdrant snapshot documentation](https://qdrant.tech/documentation/database-tutorials/create-snapshot/)
