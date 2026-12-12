# Local retrieval API

The API exposes the verified HotpotQA retrieval pipeline over HTTP. It loads BGE, the cross-encoder, and the BM25 index once at startup, then serves initial and follow-up searches from the prepared Qdrant collection.

It returns three ranked source passages with stable IDs and source URLs. Optional [original Qwen generation](generation-runtime.md) requires its verified adapter and two-GPU runtime; the default launcher remains retrieval-only. The corpus remains the separately identified 20,855-passage reconstruction.

## Run locally

Complete the [Qdrant migration setup](qdrant-migration.md) first. Then run these commands from the repository root:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-api.txt
docker compose up -d
.\.venv\Scripts\python.exe scripts\serve_retrieval_api.py
```

Wait for `Application startup complete`. Startup checks the corpus, embedding recipe, collection fingerprint, and point count before serving requests. The models may need to download on their first use. A startup error stops the server; it does not create a different index or select a fallback retriever.

Open the [search interface](http://127.0.0.1:8000/) or [interactive API docs](http://127.0.0.1:8000/docs). The launcher binds to `127.0.0.1` and runs one worker. Use `--port 8001` if port 8000 is occupied, and `--config path/to/config.yaml` for a different prepared snapshot. Data paths inside that configuration remain relative to the repository root.

Stop a foreground server with Ctrl+C. The API closes its Qdrant client and releases its model references during application shutdown. It leaves the data and Docker volume intact.

## Search interface

Enter a question or choose an example. The interface shows three ranked passages. Select **Read source** to verify a passage against Qdrant, inspect its source ID, and copy the text. Use **Search for a missing fact** for a follow-up query; it retains the original question for reranking. **Search sources** in the sidebar clears the current search.

The interface runs on the same origin as the API, with no separate frontend build or Node dependencies. It handles loading, unavailable storage, retry responses, and source verification failures. Reconnect checks current collection readiness. Question and passage text render as plain text. The source dialog supports keyboard focus and Escape, and the layout adapts to smaller screens.

Browser searches time out after 30 seconds. Corpus, readiness, and source requests time out after 10 seconds. A timeout releases the controls but does not cancel server inference; an immediate retry can receive `429` while that work finishes. A source identity or collection mismatch requires a new search and leaves copying disabled. Frontend assets revalidate on reload; restart the API after changing Python routes or static-file headers.

The original generation pipeline remains Qwen3.5-9B with LoRA RFT, multi-turn Dr. GRPO RL, and dynamic adapter gating. The interface currently exposes retrieval while the original model adapters and required generation runtime remain unavailable locally. The model loader, training code, and adapter-switching logic have been preserved.

## Endpoints

| Method | Path | Result |
| --- | --- | --- |
| GET | `/` | Local search interface |
| GET | `/healthz` | Process liveness |
| GET | `/readyz` | Current Qdrant collection readiness and fingerprint |
| GET | `/v1/corpus` | Corpus size, model revisions, retrieval settings, and generation availability |
| POST | `/v1/retrieve` | Three ranked passages for a question or follow-up query |
| GET | `/v1/sources/{source_id}` | Verified passage text for a source ID |
| GET | `/v1/generation` | Original generation readiness and blockers |
| POST | `/v1/answer` | Optional adapter-gated answer with retrieved evidence |
| GET | `/docs` | Interactive API documentation |
| GET | `/openapi.json` | API schema |

### Ask an initial question

```powershell
$question = 'The Oberoi family is part of a hotel company that has a head office in what city?'
$body = @{ query = $question } | ConvertTo-Json
$result = Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/v1/retrieve -ContentType 'application/json' -Body $body
$result.passages | Select-Object rank, title, text, source_id
```

### Search for a missing fact

Supply the original question with a more specific query. This preserves the existing follow-up reranking prompt.

```powershell
$body = @{ query = 'The Oberoi Group'; question = $question } | ConvertTo-Json
$followup = Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/v1/retrieve -ContentType 'application/json' -Body $body
$followup.passages | Select-Object rank, title, text
Invoke-RestMethod -Uri ('http://127.0.0.1:8000' + $followup.passages[0].source_url)
```

Each response includes a new `request_id`, the normalized question and query, the search type, index and pipeline fingerprints, and `elapsed_ms`. Passage ranks start at one. The source endpoint returns the same cropped text used in retrieval and reranking. A source URL identifies evidence; it does not establish that the evidence answers the question.

The vector backend and query encoding are the same ones used by the CLI. BM25 and dense retrieval each supply 60 candidates. RRF with constant 60 selects 20 passages, and the pinned cross-encoder selects three. `pipeline_fingerprint` also identifies the reranker revision and these retrieval settings.

## Limits and failures

Each query and optional question must contain 1 to 2,000 characters after trimming. Unknown request fields are rejected. The request body limit is 32 KiB, including streamed bodies without `Content-Length`.

| Status | Meaning |
| --- | --- |
| 422 | Invalid JSON, a blank or oversized field, an unknown field, or an invalid source UUID |
| 413 | Request body exceeds 32 KiB |
| 429 | Another request is using the GPU models; retry after the `Retry-After` interval |
| 503 | Retrieval is unavailable, including an unready collection or a source verification failure |
| 404 | The requested source ID does not belong to this corpus |

One inference request runs at a time. Other inference requests receive `429` rather than waiting in a model queue. Health and source endpoints can still run during inference. The launcher also limits concurrent connections to 16; Uvicorn can return `503` when that connection limit is reached.

The service checks current collection readiness before every search and verifies the returned source passages. It clears the environment's query caches after each request, including failed requests. A previous successful result cannot hide a later dependency failure. Qdrant requests have a five-second timeout; this is not an overall GPU inference deadline.

The process is intended for local development. Authentication, public hosting, multiple model workers, live index updates, and uploads remain separate work. Keep imports exclusive to the immutable snapshot and restart the API after switching index configuration. Corpus metadata remains readable during a storage outage; use `/readyz` for current readiness.

## Verification

```powershell
.\.venv\Scripts\python.exe scripts\smoke_retrieval_api.py
```

The HTTP check exercises the running models, initial and follow-up searches, source lookup, validation, request-size limits, OpenAPI, and frontend asset delivery. It writes `artifacts/retrieval_api_smoke.json`. The verified example returned `The Oberoi Group` and `Oberoi family` for both searches, and the source route returned matching text. Its measured request times are observations from those requests, not a latency benchmark.

On 11 December 2026, the regression suite passed 241 CPU tests with 12 warnings. Checks in ChatGPT's inbuilt browser verified initial and follow-up retrieval, source text and ID, copying, dialog opening focus and focus return, Escape, validation, loading controls, double-click submission handling, Ctrl+Enter, and resetting the search. Desktop and 390-pixel mobile checks found no horizontal overflow. Stopping this project's Qdrant container produced an unavailable-service error; restarting it allowed Reconnect and Try again to recover the failed search.

The [initial browser report](../artifacts/retrieval_ui_browser_check.json) records those observations. The [UI hardening report](../artifacts/retrieval_ui_hardening_check.json) adds controlled browser checks for HTTP 429, missing or mismatched sources, request timeouts, overlapping source responses, exactly one request after a double-click, and API connection loss and recovery. These failure checks use synthetic responses with the real UI assets. Real initial and follow-up retrieval and mobile controls were checked again afterward. Complete dialog focus cycling through browser chrome and clipboard permission denial remain unverified. The later [generation integration report](../artifacts/generation_integration_check.json) records 253 passing CPU tests, controlled answer UI checks, and three completed real Qwen requests on Kaggle. The [generation guide](generation-runtime.md) explains the GPU results and the remaining boundary between Kaggle and the local UI.

### Browser failure checks

Run the synthetic loopback fixture separately from the real API:

```powershell
.\.venv\Scripts\python.exe scripts\serve_retrieval_ui_fixture.py
```

Open `http://127.0.0.1:8001/?scenario=busy` in the inbuilt browser. The hardening report lists the available scenarios and expected outcomes. This server uses three synthetic sources, loads no models, and does not connect to Qdrant. Navigating to a scenario resets its request counters; `/__test__/status` exposes those counts. Use one test browser at a time because the scenario and counters belong to the server. Stop it with Ctrl+C when finished.

The API tests use a small persistent Qdrant fixture and stub model scores. They verify model loading once per lifespan, shutdown, source IDs, follow-up prompts, bounded caches, concurrent request rejection, dependency failure after a successful request, and input limits. The real HTTP check covers model integration separately.

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
$env:CUDA_VISIBLE_DEVICES='-1'
.\.venv\Scripts\python.exe -m pytest -q
Remove-Item Env:CUDA_VISIBLE_DEVICES
Remove-Item Env:PYTEST_DISABLE_PLUGIN_AUTOLOAD
```

The default CLI also uses the shared service:

```powershell
.\.venv\Scripts\python.exe scripts\query_hotpot_qdrant.py 'The Oberoi Group' --question $question
```

Its JSON response now includes source IDs, ranks, and request metadata alongside the passage text.

## References

- [FastAPI application lifespan](https://fastapi.tiangolo.com/advanced/lifespan/)
- [FastAPI synchronous route execution](https://fastapi.tiangolo.com/async/)
- [FastAPI testing](https://fastapi.tiangolo.com/tutorial/testing/)
