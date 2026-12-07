import traceback

from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from agent import compiled_graph

app = FastAPI()


class Question(BaseModel):
    query: str = Field(min_length=1, max_length=1000)


@app.post("/api/ask")
async def ask(q: Question):
    try:
        state = await run_in_threadpool(compiled_graph.invoke, {"query": q.query})
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"The question could not be answered: {e}")
    return {
        "answer": state.get("answer"),
        "action": state.get("action"),
        "media_action": state.get("media_action"),
        "media": state.get("media", []),
    }
