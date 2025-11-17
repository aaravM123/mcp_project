from fastapi import APIRouter
from pydantic import BaseModel

from src.registry.registry import ModelRegistry

router = APIRouter(prefix="/registry", tags=["registry"])

registry = ModelRegistry()


class RegisterModelRequest(BaseModel):
    name: str
    version: str
    endpoint: str


@router.post("/register")
async def register_model(request: RegisterModelRequest):
    model = registry.register_model(request.name, request.version, request.endpoint)

    return {"message": "Model successfully registered", "model": model}


@router.get("/models")
async def list_models():
    return registry.list_models()
