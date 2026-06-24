"""FastAPI dependency injection providers."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from typing import Annotated

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from redis.asyncio import Redis
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings, get_settings
from app.core.security import decode_access_token
from app.controllers.connection_manager import ConnectionManager
from app.repositories.detection_repository import DetectionRepository
from app.services.detection_service import DetectionService
from app.services.model_loader import ModelLoader

_bearer_scheme = HTTPBearer(auto_error=False)

# Module-level singletons set during application lifespan
_model_loader: ModelLoader | None = None
_detection_service: DetectionService | None = None
_redis_client: Redis | None = None
_connection_manager: ConnectionManager | None = None


def set_model_loader(loader: ModelLoader) -> None:
    """Register the global model loader instance."""
    global _model_loader
    _model_loader = loader


def set_detection_service(service: DetectionService) -> None:
    """Register the global detection service instance."""
    global _detection_service
    _detection_service = service


def set_redis_client(client: Redis) -> None:
    """Register the global Redis client instance."""
    global _redis_client
    _redis_client = client


def set_connection_manager(manager: ConnectionManager) -> None:
    """Register the global WebSocket connection manager."""
    global _connection_manager
    _connection_manager = manager


def get_connection_manager() -> ConnectionManager:
    """Return the WebSocket connection manager."""
    if _connection_manager is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Connection manager is not initialized",
        )
    return _connection_manager


def get_model_loader_optional() -> ModelLoader | None:
    """Return the model loader without raising if unavailable."""
    return _model_loader


def get_model_loader() -> ModelLoader:
    """Return the loaded model loader or raise 503."""
    if _model_loader is None or not _model_loader.is_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Detection model is not loaded",
            headers={"Retry-After": "10"},
        )
    return _model_loader


def get_detection_service() -> DetectionService:
    """Return the detection service or raise 503."""
    if _detection_service is None or not _detection_service.is_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Detection service is not ready",
            headers={"Retry-After": "10"},
        )
    return _detection_service


def get_model_loader_for_switch() -> ModelLoader:
    """Return model loader for switch ops (allows switch even if model unloaded)."""
    if _model_loader is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model loader is not initialized",
            headers={"Retry-After": "10"},
        )
    return _model_loader


def get_detection_service_for_switch() -> DetectionService:
    """Return detection service for switch ops (does not require loaded model)."""
    if _detection_service is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Detection service is not initialized",
            headers={"Retry-After": "10"},
        )
    return _detection_service


def get_redis() -> Redis:
    """Return the Redis client or raise 503."""
    if _redis_client is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Redis is not connected",
            headers={"Retry-After": "5"},
        )
    return _redis_client


async def get_db_session() -> AsyncGenerator[AsyncSession, None]:
    """Yield an async database session."""
    from app.core.database import async_session_factory

    async with async_session_factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


async def get_detection_repository(
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> DetectionRepository:
    """Provide a detection repository bound to the current session."""
    return DetectionRepository(session)


async def get_current_user(
    credentials: Annotated[
        HTTPAuthorizationCredentials | None, Depends(_bearer_scheme)
    ],
) -> str:
    """Validate JWT and return the authenticated subject (client_id)."""
    if credentials is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing authentication credentials",
            headers={"WWW-Authenticate": "Bearer"},
        )
    payload = decode_access_token(credentials.credentials)
    if payload is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    subject = payload.get("sub")
    if not subject:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token payload",
        )
    return str(subject)


SettingsDep = Annotated[Settings, Depends(get_settings)]
ModelLoaderDep = Annotated[ModelLoader, Depends(get_model_loader)]
ModelLoaderSwitchDep = Annotated[ModelLoader, Depends(get_model_loader_for_switch)]
DetectionServiceDep = Annotated[DetectionService, Depends(get_detection_service)]
DetectionServiceSwitchDep = Annotated[
    DetectionService, Depends(get_detection_service_for_switch)
]
RedisDep = Annotated[Redis, Depends(get_redis)]
DetectionRepoDep = Annotated[DetectionRepository, Depends(get_detection_repository)]
CurrentUserDep = Annotated[str, Depends(get_current_user)]
ConnectionManagerDep = Annotated[ConnectionManager, Depends(get_connection_manager)]
