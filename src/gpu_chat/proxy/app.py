"""FastAPI application wiring together telemetry polling, prompt injection, and Ollama proxying."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator

import httpx
from fastapi import FastAPI

from gpu_chat.config import CONFIG, AppConfig
from gpu_chat.hardware.registry import TelemetryRegistry
from gpu_chat.proxy.routes import router

import logging
import sys


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

def _configure_logging(level: int = logging.INFO) -> None:
    pkg_logger = logging.getLogger("gpu_chat")
    pkg_logger.setLevel(level)
    pkg_logger.propagate = False

    if not pkg_logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setLevel(level)
        handler.setFormatter(
            logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
        )
        pkg_logger.addHandler(handler)


logger = logging.getLogger(__name__)
_configure_logging()


def create_app(config: AppConfig = CONFIG) -> FastAPI:
    """Create and configure the FastAPI proxy application."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        registry = TelemetryRegistry(config=config)
        http_client = httpx.AsyncClient(
            base_url=config.ollama_upstream_url,
            timeout=httpx.Timeout(config.request_timeout_sec, connect=10.0),
        )

        app.state.config = config
        app.state.registry = registry
        app.state.http_client = http_client

        await registry.start()
        logger.info(
            "GPU Chat proxy started on %s:%s -> upstream %s (tracked GPUs: %s)",
            config.proxy_host,
            config.proxy_port,
            config.ollama_upstream_url,
            registry.tracked_gpu_indices,
        )

        try:
            yield
        finally:
            await registry.stop()
            await http_client.aclose()
            logger.info("GPU Chat proxy stopped cleanly.")

    app = FastAPI(
        title="Chat With Your GPU Proxy",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.include_router(router)
    return app


app = create_app(CONFIG)