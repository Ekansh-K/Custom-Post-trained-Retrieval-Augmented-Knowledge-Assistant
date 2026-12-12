"""Serve synthetic UI failures on loopback without loading models or Qdrant."""
import asyncio
from pathlib import Path
import uuid

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import uvicorn

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "src/posttrain/api/static"
app = FastAPI()
@app.middleware("http")
async def no_cache(request, call_next):
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    return response


app.mount("/assets", StaticFiles(directory=STATIC), name="assets")
mode = "success"
counts = {"retrieve": 0, "source": 0, "answer": 0}
fingerprint = "ui-fixture-index"
sources = [{"source_id": str(uuid.uuid5(uuid.NAMESPACE_URL, f"ui-fixture-{i}")),
    "title": f"UI fixture source {i}", "text": f"Synthetic passage {i} for browser failure testing."}
    for i in range(1, 10)]
for source in sources:
    source["source_url"] = f"/v1/sources/{source['source_id']}"


@app.get("/")
async def index(scenario: str = "success"):
    global mode, counts
    mode, counts = scenario, {"retrieve": 0, "source": 0, "answer": 0}
    return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-store"})


@app.get("/__test__/status")
async def status():
    return {"fixture": True, "mode": mode, "counts": counts}


@app.get("/v1/corpus")
async def corpus():
    return {"index_fingerprint": fingerprint, "document_count": len(sources),
            "baseline_kind": "ui_fixture", "answer_generation": False}


@app.get("/readyz")
async def ready():
    if mode == "readiness-timeout":
        await asyncio.sleep(15)
    return {"status": "ready", "index_fingerprint": fingerprint}


@app.post("/v1/retrieve")
async def retrieve(request: Request):
    counts["retrieve"] += 1
    scenario, attempt = mode, counts["retrieve"]
    body = await request.json()
    if scenario == "busy" and attempt == 1:
        return JSONResponse({"detail": "fixture busy"}, status_code=429, headers={"Retry-After": "1"})
    if scenario == "timeout" and attempt == 1:
        await asyncio.sleep(35)
    elif scenario == "slow":
        await asyncio.sleep(2)
    return {"request_id": str(uuid.uuid4()), "query": body["query"],
        "question": body.get("question") or body["query"],
        "search_type": "followup" if body.get("question") else "initial",
        "index_fingerprint": fingerprint, "pipeline_fingerprint": "ui-fixture-pipeline",
        "elapsed_ms": 10, "passages": [{**s, "rank": i} for i, s in enumerate(sources[:3], 1)]}


@app.get("/v1/generation")
async def generation_status():
    return {"ready": mode.startswith("generation"), "policy": "synthetic_ui_fixture"}


@app.post("/v1/answer")
async def answer(request: Request):
    counts["answer"] += 1
    body = await request.json()
    if mode == "generation-error" and counts["answer"] == 1:
        return JSONResponse({"detail": {"code": "generation_unavailable",
            "message": "Synthetic generation failure. Try again."}}, status_code=503)
    if mode == "generation-slow":
        await asyncio.sleep(2)
    return {"question": body["question"], "search_type": "answer",
        "answer": "Synthetic fixture answer <b>plain text</b>", "abstained": False,
        "index_fingerprint": fingerprint, "elapsed_ms": 2000,
        "passages": [{**s, "rank": i} for i, s in enumerate(sources, 1)]}


@app.get("/v1/sources/{source_id}")
async def source(source_id: str):
    counts["source"] += 1
    if mode == "missing":
        return JSONResponse({"detail": "fixture missing"}, status_code=404)
    if mode == "source-timeout":
        await asyncio.sleep(15)
    if mode == "source-race" and source_id == sources[0]["source_id"]:
        await asyncio.sleep(2)
    found = next(s for s in sources if s["source_id"] == source_id)
    if mode == "source-id-mismatch":
        found = sources[1]
    return {"index_fingerprint": "changed-fixture" if mode == "mismatch" else fingerprint,
            "source": found}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8001)
