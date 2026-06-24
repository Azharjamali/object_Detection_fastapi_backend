"""FastAPI application entry point with lifespan management."""

from __future__ import annotations

import sys
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger
from redis.asyncio import Redis

from app.controllers.connection_manager import ConnectionManager
from app.controllers.websocket_controller import WebSocketController
from app.core.config import get_settings
from app.core.database import close_db
from app.core.migrations import run_migrations_async
from app.core.dependencies import (
    set_connection_manager,
    set_detection_service,
    set_model_loader,
    set_redis_client,
)
from app.core.exceptions import register_exception_handlers
from app.core.middleware import RequestLoggingMiddleware
from app.routers.api_router import api_router
from app.routers.ws_router import create_ws_router
from app.services.detection_service import DetectionService
from app.services.model_loader import ModelLoader


def configure_logging() -> None:
    """Configure loguru with settings from config."""
    settings = get_settings()
    logger.remove()
    logger.add(
        sys.stderr,
        level=settings.log_level,
        format=(
            "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
            "<level>{level: <8}</level> | "
            "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> — "
            "<level>{message}</level>"
        ),
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application startup and shutdown lifecycle."""
    settings = get_settings()
    configure_logging()
    logger.info("Starting {} v{}", settings.app_name, settings.app_version)

    # 1. Database + migrations
    try:
        await run_migrations_async()
        logger.info("Database migrations applied")
    except Exception as exc:
        logger.warning("Migration failed (tables may already exist): {}", exc)

    # 2. Redis (optional — app runs without it for local dev)
    redis_client: Redis | None = None
    try:
        candidate = Redis.from_url(
            settings.redis_url,
            encoding="utf-8",
            decode_responses=True,
        )
        await candidate.ping()
        redis_client = candidate
        set_redis_client(redis_client)
        logger.info("Redis connected")
    except Exception as exc:
        logger.warning("Redis connection failed: {} — running without Redis", exc)
        redis_client = None

    # 3. Load YOLO model
    model_loader = ModelLoader(settings)
    try:
        model_loader.load()
        warmup_ms = model_loader.warmup()
        set_model_loader(model_loader)
        logger.info(
            "Model ready — name={}, device={}, classes={}, warmup={:.1f}ms",
            model_loader.current_model_name,
            model_loader.device,
            model_loader.num_classes,
            warmup_ms,
        )
    except Exception as exc:
        logger.error("Model loading failed: {}", exc)
        set_model_loader(model_loader)

    # 4. Detection service
    detection_service = DetectionService(model_loader, settings)
    set_detection_service(detection_service)

    # 5. WebSocket infrastructure
    manager = ConnectionManager(settings, redis_client)
    set_connection_manager(manager)
    ws_controller = WebSocketController(manager, detection_service, settings)
    app.include_router(create_ws_router(ws_controller))

    logger.info("Application startup complete")
    yield

    # Shutdown
    logger.info("Shutting down...")
    await manager.disconnect_all()
    detection_service.close()
    if model_loader.is_loaded:
        model_loader.unload()
    if redis_client:
        await redis_client.close()
    await close_db()
    logger.info("Shutdown complete")


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    settings = get_settings()

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "Production-ready object detection API with WebSocket support for Flutter"
        ),
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.add_middleware(RequestLoggingMiddleware)
    register_exception_handlers(app)
    app.include_router(api_router)

    return app


app = create_app()
