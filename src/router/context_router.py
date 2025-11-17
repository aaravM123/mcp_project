import httpx

from src.api.registry_routes import registry
from src.batching.batcher import BatcherEngine
from src.core.metrics import router_decision_counter
from src.inference.callModels import AnthropicCaller, GeminiCaller, OpenAICaller
from src.models.inference import InferenceRequest, InferenceResponse


class ContextRouter:
    def __init__(self):
        self.fallback_order = [
            ("gpt4", "latest"),
            ("mistral", "7b"),
        ]
        self.batch_engine = BatcherEngine(self.__batch_call)
        self.caller_map = {
            "gpt": OpenAICaller,
            "gpt-3.5-turbo": OpenAICaller,
            "gpt-4": OpenAICaller,
            "gpt4": OpenAICaller,
            "claude": AnthropicCaller,
            "claude-3": AnthropicCaller,
            "gemini": GeminiCaller,
        }
        self.model_name_map = {
            "gpt4": "gpt-3.5-turbo",
            "gpt-4": "gpt-4",
            "claude": "claude-3-haiku-20240307",
            "claude-3": "claude-3-haiku-20240307",
            "gemini": "gemini-2.0-flash-exp",
        }

    def select_model(self, request: InferenceRequest):
        model = None
        if request.model_int:
            name, version = request.model_int.split(":")
            model = registry.get_model(name, version)
        elif len(request.prompt) < 100:
            model = registry.get_model("mistral", "7b")
        else:
            model = registry.get_model("claude", "latest")

        if model:
            router_decision_counter.labels(model=model.name).inc()

        return model

    def _get_caller_class(self, model_name: str):
        model_lower = model_name.lower()
        for key, caller_class in self.caller_map.items():
            if key in model_lower:
                return caller_class
        return OpenAICaller

    async def call_model(self, model, request: InferenceRequest):
        caller_class = self._get_caller_class(model.name)

        api_model_name = self.model_name_map.get(model.name.lower(), model.name)

        caller = caller_class(model_name=api_model_name)

        response_text = await caller.call(request.prompt)
        return {"response": response_text}

    async def infer(self, request: InferenceRequest):
        model = self.select_model(request)

        try:
            output = await self.call_model(model, request)
            return InferenceResponse(
                model_used=model.name, output=output, fallback_used=False
            )
        except Exception:
            pass

        for name, version in self.fallback_order:
            fallback = registry.get_model(name, version)
            if fallback is None:
                continue
            try:
                output = await self.call_model(fallback, request)
                return InferenceResponse(
                    model_used=fallback.name, output=output, fallback_used=True
                )
            except Exception:
                continue

        raise Exception("All models failed during inference.")

    async def batched_model_call(self, model, prompts: list[str]):
        async with httpx.AsyncClient() as client:
            resp = await client.post(
                f"{model.endpoint}/infer_batch",
                json={"prompts": prompts},
            )
        resp.raise_for_status()
        return resp.json()["outputs"]

    async def __batch_call(self, prompts: list[str]):
        model = registry.get_model("gpt4", "latest")
        if model is None:
            raise Exception("Model not found for batch call")
        return await self.batched_model_call(model, prompts)
