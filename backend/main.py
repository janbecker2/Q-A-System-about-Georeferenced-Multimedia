import threading
import traceback
from typing import Optional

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


# ---- video search (relevance ranking) -----------------------------------------------
class VideoSearchRequest(BaseModel):
    landmark: Optional[str] = None      # key of ranking.LANDMARKS, e.g. "lamberti"
    query: Optional[str] = Field(default=None, max_length=500)   # free text, e.g. "christmas market"
    lat: Optional[float] = Field(default=None, ge=-90, le=90)    # alternative to landmark
    lon: Optional[float] = Field(default=None, ge=-180, le=180)
    radius_km: Optional[float] = Field(default=None, gt=0, le=10)
    n: int = Field(default=10, ge=1, le=50)


_ranking = None
_ranking_lock = threading.Lock()


def get_ranking():
    """Load the index on the first video request, not at import time (thread-safe)."""
    global _ranking
    if _ranking is None:
        with _ranking_lock:
            if _ranking is None:
                import ranking
                ranking.load()          # data folder: DATA_DIR env var, else <repo>/data
                _ranking = ranking
    return _ranking


@app.post("/videos/search")
def videos_search(req: VideoSearchRequest):
    if not (req.landmark or (req.query and req.query.strip())):
        raise HTTPException(status_code=400, detail="Provide a landmark or a query text.")
    has_place = bool(req.landmark) or (req.lat is not None and req.lon is not None)
    try:
        videos = get_ranking().run_query(
            query=req.query or "",
            landmark=req.landmark,
            lat=req.lat,
            lon=req.lon,
            radius_km=req.radius_km,
            media_type="video",
            # spatial methods need a place; without one, fall back to text-only ranking
            method=None if has_place else "hybrid",
            n=req.n,
        )
    except ValueError as e:             # unknown landmark, missing inputs
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Video search failed: {e}")
    return {"videos": videos}