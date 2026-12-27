"""FastAPI application entry point for CodeInsight AI."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.app.api import assistant, github, knowledge, system
from backend.app.config import FRONTEND_DIR, configure_logging, get_settings
from backend.app.core.model_manager import get_model_manager

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI):
    settings = get_settings()
    configure_logging(settings.log_level)
    logger.info("Starting %s (%s)", settings.app_name, settings.app_env)
    if settings.auto_load_model_on_startup:
        try:
            get_model_manager().load_local_model()
        except Exception as exc:
            logger.warning("Startup model preload skipped due to error: %s", exc)
    yield
    logger.info("Shutting down %s", settings.app_name)


def create_app() -> FastAPI:
    settings = get_settings()

    app = FastAPI(
        title="CodeInsight AI API",
        description=(
            "Intelligent Code Assistant powered by Retrieval-Augmented Generation (RAG), "
            "Hugging Face Transformers, FAISS, and GitHub Repository Analysis."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(assistant.router)
    app.include_router(knowledge.router)
    app.include_router(github.router)
    app.include_router(system.router)

    # Serve modular frontend assets cleanly from FastAPI
    if FRONTEND_DIR.exists():
        css_dir = FRONTEND_DIR / "css"
        js_dir = FRONTEND_DIR / "js"
        if css_dir.exists():
            app.mount("/css", StaticFiles(directory=str(css_dir)), name="css")
        if js_dir.exists():
            app.mount("/js", StaticFiles(directory=str(js_dir)), name="js")

        @app.get("/", include_in_schema=False)
        def serve_index() -> FileResponse:
            return FileResponse(str(FRONTEND_DIR / "index.html"))

    return app


app = create_app()
