from fastapi import FastAPI
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel

from agent import compiled_graph

app = FastAPI()


class Question(BaseModel):
    query: str


@app.post("/api/ask")
async def ask(q: Question):
    state = await run_in_threadpool(compiled_graph.invoke, {"query": q.query})
    return {
        "answer": state.get("answer"),
        "action": state.get("action"),
        "media_action": state.get("media_action"),
        "media": state.get("media", []),
    }