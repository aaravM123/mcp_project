from fastapi import APIRouter, HTTPException

from src.models.inference import InferenceRequest
from src.router.context_router import ContextRouter

router = APIRouter(prefix="/infer", tags=["inference"])

router_engine = ContextRouter()


@router.post("/")
async def infer(request: InferenceRequest):
    try:
        result = await router_engine.batch_engine.submit(request.prompt)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
