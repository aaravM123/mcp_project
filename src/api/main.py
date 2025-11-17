import asyncio

import httpx
from fastapi import FastAPI
from prometheus_fastapi_instrumentator import Instrumentator

from src.api.inference_routes import router as inference_router
from src.api.registry_routes import registry
from src.api.registry_routes import router as registry_router
from src.core.logging_config import setup_logging


async def health_check_task():
    async with httpx.AsyncClient(timeout=2.0) as client:
        while True:
            models = registry.list_models()
            for m in models:
                try:
                    resp = await client.get(f"{m.endpoint}/health")
                    if resp.status_code == 200:
                        registry.update_status(m.name, m.version, "healthy")
                    else:
                        registry.update_status(m.name, m.version, "unhealthy")
                except Exception:
                    registry.update_status(m.name, m.version, "unknown")
            await asyncio.sleep(5)


def create_app() -> FastAPI:
    app = FastAPI()

    setup_logging()

    @app.on_event("startup")
    async def startup_event():
        Instrumentator().instrument(app).expose(app)
        asyncio.create_task(health_check_task())

    app.include_router(registry_router)
    app.include_router(inference_router)
    return app


app = create_app()
