from fastapi import APIRouter, Request
from pydantic import BaseModel

from app.observability import log_connection

router = APIRouter(tags=["health"])


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str


@router.get("/health", response_model=HealthResponse)
async def health_check(request: Request) -> HealthResponse:
    """Return a dependency-free liveness response."""
    log_connection(request, "GymBro vision health check received")
    return HealthResponse(status="ok", service="gymbro-vision", version="0.1.0")
