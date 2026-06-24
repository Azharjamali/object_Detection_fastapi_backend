"""Run Alembic migrations programmatically on startup."""

import asyncio
from pathlib import Path

from alembic import command
from alembic.config import Config
from loguru import logger


def run_migrations() -> None:
    """Apply all pending Alembic migrations."""
    project_root = Path(__file__).resolve().parent.parent.parent
    alembic_cfg = Config(str(project_root / "alembic.ini"))
    command.upgrade(alembic_cfg, "head")
    logger.info("Alembic migrations applied")


async def run_migrations_async() -> None:
    """Run migrations in a thread pool to avoid blocking the event loop."""
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(None, run_migrations)
