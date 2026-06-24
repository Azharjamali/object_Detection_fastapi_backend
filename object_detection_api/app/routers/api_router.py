"""HTTP API route mounting."""

from fastapi import APIRouter

from app.controllers.detection_controller import router as detection_router

api_router = APIRouter()
api_router.include_router(detection_router)
