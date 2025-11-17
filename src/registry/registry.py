from dataclasses import dataclass
from datetime import datetime
from typing import Dict, Optional


@dataclass
class ModelInfo:
    name: str
    version: str
    endpoint: str
    status: str = "unknown"
    last_heartbeat: Optional[datetime] = None


class ModelRegistry:
    def __init__(self):
        self.models: Dict[str, ModelInfo] = {}

    def register_model(self, name: str, version: str, endpoint: str):
        key = f"{name}:{version}"
        self.models[key] = ModelInfo(
            name=name,
            version=version,
            endpoint=endpoint,
            status="unknown",
            last_heartbeat=None,
        )
        return self.models[key]

    def deregister_model(self, name: str, version: str):
        key = f"{name}:{version}"
        return self.models.pop(key, None)

    def list_models(self):
        return list(self.models.values())

    def update_status(self, name: str, version: str, status: str):
        key = f"{name}:{version}"
        if key in self.models:
            self.models[key].status = status
            self.models[key].last_heartbeat = datetime.utcnow()

    def get_model(self, name: str, version: str):
        key = f"{name}:{version}"
        return self.models.get(key)
