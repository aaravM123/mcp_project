import asyncio
import time
from typing import Callable, List

from src.core.metrics import batch_size_histogram, inference_latency


class BatchRequest:
    def __init__(self, prompt: str):
        self.prompt = prompt
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = asyncio.get_event_loop()
        self.future: asyncio.Future = loop.create_future()


class BatcherEngine:
    def __init__(self, model_call_fn: Callable, batch_interval_ms: int = 20):
        self.queue: asyncio.Queue[BatchRequest] = asyncio.Queue()
        self.model_call_fn = model_call_fn
        self.batch_interval_ms = batch_interval_ms / 1000

        try:
            loop = asyncio.get_running_loop()
            loop.create_task(self.batch_worker())
        except RuntimeError:
            asyncio.ensure_future(self.batch_worker())

    async def submit(self, prompt: str) -> str:
        request = BatchRequest(prompt)
        await self.queue.put(request)
        return await request.future

    async def batch_worker(self):
        while True:
            await asyncio.sleep(self.batch_interval_ms)

            batch: List[BatchRequest] = []
            while not self.queue.empty():
                batch.append(await self.queue.get())

            if not batch:
                continue

            prompts = [b.prompt for b in batch]

            batch_size_histogram.observe(len(batch))

            start = time.time()
            try:
                results = await self.model_call_fn(prompts)
                inference_latency.observe(time.time() - start)
            except Exception as e:
                inference_latency.observe(time.time() - start)
                for req in batch:
                    req.future.set_exception(e)
                continue

            for req, output in zip(batch, results):
                req.future.set_result(output)
