from typing import Any, Optional

from pydantic import BaseModel


class InferenceRequest(BaseModel):
    prompt: str
    model_int: Optional[str] = None


class InferenceResponse(BaseModel):
    model_used: str
    output: Any
    fallback_used: bool = False
