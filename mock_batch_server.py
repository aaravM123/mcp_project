from fastapi import FastAPI

app = FastAPI()


@app.post("/infer_batch")
async def infer_batch(data: dict):
    prompts = data["prompts"]
    outputs = [f"Output for prompt: {prompt}" for prompt in prompts]
    return {"outputs": outputs}
