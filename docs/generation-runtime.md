# Original Qwen generation runtime

The API can run the existing `g2_gated_v2` inference policy with `Qwen/Qwen3.5-9B`. It disables the original short-answer LoRA adapter for multi-hop search, then enables it for answer extraction. It reuses `rollout_upgraded`, `deduplicate_passages`, `extract_answer_single_turn`, and the original FP16 loader. The RFT and Dr. GRPO training code is unchanged. Serving this policy does not perform training or load the separate Stage 2 RL checkpoint.

Generation is optional. Without a verified checkpoint and compatible runtime, retrieval remains available, `/v1/generation` reports `ready: false`, and `/v1/answer` returns `503`. The browser shows **Generate answer** only when the runtime reports readiness.

## Verified adapter source

The signed-in Kaggle account can access the private [original Gated V2 notebook](https://www.kaggle.com/code/akshitad23/ta-hotpot-qwen35-gated-v2). Its saved `upgrade-results/input-adapter` directory contains the 86.62 MB adapter and its configuration. The original notebook records this weight checksum:

```text
67dab8bb7174a516324159f53e2678c1490dc7a1fa8087aaf5e1be7a5af791d6
```

The serving configuration requires that checksum, a LoRA configuration for the pinned Qwen model, and the original model revision. It does not fall back to a base model, a new adapter, or a smaller model when checks fail. This laptop has one 6 GB GPU; the original loader requires two GPUs, with 10 GiB and 12 GiB available for model placement.

## Kaggle notebook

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

CPU tests use scripted model turns with the real rollout, adapter switching, retrieval fixture, and API. They check policy behavior and failure handling, not Qwen answer quality. Browser fixture checks use synthetic answers and verify controls, source reading, safe text rendering, retry, reset, duplicate prevention, and the mobile layout. The saved Kaggle outputs establish real GPU execution. The laptop UI remains retrieval-only because it has no compatible local generation runtime or live connection to Kaggle.
