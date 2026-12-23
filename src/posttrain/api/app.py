"""FastAPI app with one retrieval service per process."""
from __future__ import annotations

from contextlib import asynccontextmanager
import logging
from pathlib import Path
from typing import Callable
from uuid import UUID

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from starlette.concurrency import run_in_threadpool
from starlette.staticfiles import StaticFiles

from posttrain.api.schemas import AnswerRequest, AnswerWithRelatedArticle, RetrieveRequest, RetrieveResponse, SourceResponse
from posttrain.generate.service import GenerationUnavailable, load_generation_service
from posttrain.retrieve.service import (
    RetrievalBusy, RetrievalService, RetrievalUnavailable, SourceNotFound, load_retrieval_service,
)

ROOT = Path(__file__).resolve().parents[3]
MAX_BODY_BYTES = 32 * 1024
STATIC = Path(__file__).with_name("static")
logger = logging.getLogger(__name__)


class RevalidatedStaticFiles(StaticFiles):
    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response


class BodyLimitMiddleware:
    """Bound buffered JSON bodies, including requests without Content-Length."""
    def __init__(self, app, max_bytes=MAX_BODY_BYTES):
        self.app, self.max_bytes = app, max_bytes

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST":
            return await self.app(scope, receive, send)
        chunks, size = [], 0
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            chunk = message.get("body", b"")
            size += len(chunk)
            if size > self.max_bytes:
                return await JSONResponse(status_code=413, content={"detail": {
                    "code": "body_too_large", "message": "Request body exceeds 32 KiB"}})(scope, receive, send)
            chunks.append(chunk)
            if not message.get("more_body", False):
                break
        body, delivered = b"".join(chunks), False

        async def buffered_receive():
            nonlocal delivered
            if delivered:
                return await receive()
            delivered = True
            return {"type": "http.request", "body": body, "more_body": False}

        await self.app(scope, buffered_receive, send)


def create_app(config_path: Path | None = None, *, service_factory: Callable[[], RetrievalService] | None = None,
               generation_config_path: Path | None = None, generation_factory=None, kaggle=False) -> FastAPI:
    if kaggle:
        from posttrain.generate.live import LiveGeneration
        from starlette.middleware.trustedhost import TrustedHostMiddleware

        if generation_config_path or generation_factory:
            raise ValueError("Select a single generation runtime")
        generation_factory = lambda retrieval: LiveGeneration(retrieval, ROOT)

    def default_factory():
        return load_retrieval_service(config_path or ROOT / "configs/qdrant.hotpot.yaml", project_root=ROOT)

    @asynccontextmanager
    async def lifespan(app):
        service = await run_in_threadpool(service_factory or default_factory)
        app.state.retrieval = service
        app.state.generation = None
        try:
            factory = generation_factory or (lambda retrieval: load_generation_service(
                generation_config_path, retrieval, project_root=ROOT))
            app.state.generation = await run_in_threadpool(factory, service)
            yield
        finally:
            if app.state.generation is not None:
                await run_in_threadpool(app.state.generation.close)
                app.state.generation = None
            await run_in_threadpool(service.close)
            app.state.retrieval = None

    app = FastAPI(title="HotpotQA retrieval API", version="0.1.0", lifespan=lifespan,
                  description="Hybrid passage retrieval with optional original Qwen adapter-gated answer generation.")
    app.state.retrieval = None
    app.state.generation = None
    app.add_middleware(BodyLimitMiddleware)
    if kaggle:
        app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])

        @app.post("/v1/generation/session", include_in_schema=False)
        async def session(request: Request):
            if (request.headers.get("origin") != "http://" + request.headers["host"]
                    or request.headers.get("content-type") != "application/json"):
                return JSONResponse(status_code=403, content={"detail": "Use the local search page."})
            try:
                data = await request.json()
            except (ValueError, UnicodeError):
                data = None
            generation = request.app.state.generation
            if data == {"disconnect": True}:
                return await run_in_threadpool(generation.disconnect)
            if isinstance(data, dict) and isinstance(data.get("url"), str):
                return await run_in_threadpool(generation.connect, data["url"])
            return JSONResponse(status_code=400, content={"detail": "Invalid session request."})
    app.mount("/assets", RevalidatedStaticFiles(directory=STATIC), name="assets")

    @app.get("/", include_in_schema=False)
    def search_interface():
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})

    def service(request: Request) -> RetrievalService:
        if request.app.state.retrieval is None:
            raise RetrievalUnavailable("Retrieval service has not started")
        return request.app.state.retrieval

    @app.exception_handler(RetrievalBusy)
    async def busy_handler(request, error):
        return JSONResponse(status_code=429, headers={"Retry-After": "1"}, content={"detail": {
            "code": "retrieval_busy", "message": "Another retrieval request is running. Retry shortly."}})

    @app.exception_handler(RetrievalUnavailable)
    async def unavailable_handler(request, error):
        logger.warning("Retrieval unavailable", exc_info=error)
        return JSONResponse(status_code=503, content={"detail": {
            "code": "retrieval_unavailable", "message": "The retrieval service is unavailable."}})

    @app.exception_handler(SourceNotFound)
    async def missing_handler(request, error):
        return JSONResponse(status_code=404, content={"detail": {
            "code": "source_not_found", "message": "Source ID does not belong to this corpus."}})

    @app.exception_handler(GenerationUnavailable)
    async def generation_unavailable_handler(request, error):
        return JSONResponse(status_code=503, content={"detail": {
            "code": "generation_unavailable", "message": str(error)}})

    @app.get("/healthz", tags=["status"])
    def health():
        return {"status": "ok"}

    @app.get("/readyz", tags=["status"], responses={503: {"description": "Retrieval index unavailable"}})
    def ready(request: Request):
        return service(request).ready()

    @app.get("/v1/corpus", tags=["retrieval"])
    def corpus(request: Request):
        info = service(request).describe()
        generation = request.app.state.generation
        info["answer_generation"] = generation is not None and generation.status()["ready"]
        return info

    @app.get("/v1/generation", tags=["generation"])
    def generation_status(request: Request):
        generation = request.app.state.generation
        if generation is None:
            return {"ready": False, "blockers": [{"code": "not_started", "message": "Generation has not started."}]}
        return generation.status()

    @app.post("/v1/answer", response_model=AnswerWithRelatedArticle, response_model_exclude_none=True,
              tags=["generation"], responses={
        429: {"description": "Retrieval or generation is busy"},
        503: {"description": "Original generation assets or runtime are unavailable"}})
    def answer(body: AnswerRequest, request: Request):
        generation = request.app.state.generation
        if generation is None:
            raise GenerationUnavailable("Original answer generation is unavailable.")
        response = generation.answer(body.question)
        return {**response, "related_article": service(request).related_article(response)}

    @app.post("/v1/retrieve", response_model=RetrieveResponse, tags=["retrieval"], responses={
        413: {"description": "Request body exceeds 32 KiB"},
        429: {"description": "Retrieval models busy; retry after one second"},
        503: {"description": "Retrieval unavailable"}})
    def retrieve(body: RetrieveRequest, request: Request):
        return service(request).retrieve(body.query, question=body.question)

    @app.get("/v1/sources/{source_id}", response_model=SourceResponse, tags=["retrieval"], responses={
        404: {"description": "Unknown source ID"}, 503: {"description": "Source index unavailable"}})
    def source(source_id: UUID, request: Request):
        return service(request).source(str(source_id))

    return app
