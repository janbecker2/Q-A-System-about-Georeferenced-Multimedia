"""
Relevance ranking for Münster videos (YouTube) and street-level images (Mapillary).

Single source of truth: the app (backend/) and the offline evaluation notebook
both import THIS file, so the code that was evaluated is the code that is deployed.
(The evaluation notebook is kept outside this repository.)

Methods (Spatial Information Search, LE04):
  videos : bm25 | dense | hybrid        topical similarity (sparse / dense / both, slides 17-25)
           hybrid_rrf                   topical + spatial as rank aggregation (slide 40)
           hybrid_weighted              topical + spatial as convex combination (slide 38)
  images : distance_only                geographic distance, images have no text (slide 29)
           facing                       distance + "is the camera looking at the landmark"
                                        (own extension, not from the lecture)

Usage
-----
    import ranking
    ranking.load()                             # once at startup (a few seconds)
    ranking.run_query(landmark="lamberti")     # videos about the Lambertikirche, list of dicts
    ranking.run_query("Lamberti", lat=51.9625, lon=7.6282, radius_km=0.15)
    ranking.run_query(landmark="lamberti", media_type="image")

Data folder: load(data_dir) argument > DATA_DIR environment variable > <repo>/data
"""
from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd

MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
YOUTUBE_FILE = "youtube_muenster_stadtteile_filtered.geojson"
MAPILLARY_FILE = "mapillary_muenster.geojson"

# <repo>/data when this file is <repo>/backend/ranking.py (independent of the working directory)
DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data"

VIDEO_METHODS = ("bm25", "dense", "hybrid", "hybrid_rrf", "hybrid_weighted")
IMAGE_METHODS = ("distance_only", "facing")

# Defaults chosen from a hand-labeled evaluation of 14 queries (7 landmarks x video/image):
# videos P@10 0.77-0.87 (all setups similar), images P@10 0.19-0.29.
DEFAULTS = {
    "video": {"method": "hybrid_weighted", "alpha": 0.6},
    "image": {"method": "distance_only"},
}

LANDMARKS = {
    "hbf":            dict(lat=51.9566, lon=7.6357, radius=0.30, text="hauptbahnhof bahnhof hbf central station"),
    "dom":            dict(lat=51.9627, lon=7.6256, radius=0.25, text="dom paulusdom st paulus domplatz cathedral"),
    "lamberti":       dict(lat=51.9625, lon=7.6282, radius=0.15, text="lambertikirche lamberti st lamberti kirche"),
    "prinzipalmarkt": dict(lat=51.9618, lon=7.6272, radius=0.20, text="prinzipalmarkt prinzipal markt altstadt"),
    "schloss":        dict(lat=51.9635, lon=7.6125, radius=0.40, text="schloss münster palace"),
    "aasee":          dict(lat=51.9510, lon=7.6080, radius=1.20, text="aasee see lake"),
    "promenade":      dict(lat=51.9630, lon=7.6270, radius=1.00, text="promenade ring fahrradpromenade"),
}

# ---- module state, filled by load() -------------------------------------------------
items = None      # GeoDataFrame, RangeIndex; row i <-> E[i] <-> bm25 document i
bm25 = None
model = None
E = None          # (n_items, dim) normalized embeddings; all-zero rows for items without text


# ---- small helpers ------------------------------------------------------------------
def tok(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def mm(x):
    """Min-max normalization to [0, 1]."""
    return (x - x.min()) / (x.max() - x.min() + 1e-9)


def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(a))


def bearing_deg(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dl = np.radians(lon2 - lon1)
    x = np.sin(dl) * np.cos(p2)
    y = np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl)
    return (np.degrees(np.arctan2(x, y)) + 360) % 360


def facing_score(df, lat, lon, fov=60, neutral=0.5):
    """1 = camera looks straight at (lat, lon); 0 = looks >= fov degrees away; panoramas / no compass -> neutral."""
    b = bearing_deg(df.geometry.y, df.geometry.x, lat, lon)
    diff = np.abs((b - df["compass_angle"] + 180) % 360 - 180)
    score = np.clip(1 - diff / fov, 0, 1)
    pano = df["is_pano"].astype(str).str.lower().isin(["true", "1"])
    return np.where(pano | df["compass_angle"].isna(), neutral, score)


def _need_loaded():
    if items is None:
        raise RuntimeError("ranking.load() must be called once before ranking.")


def _time_filter(df, since=None, until=None, months=None):
    if since:  df = df[df.captured_at >= pd.Timestamp(since, tz="UTC")]
    if until:  df = df[df.captured_at <= pd.Timestamp(until, tz="UTC")]
    if months: df = df[df.captured_at.dt.month.isin(months)]
    return df


def _embed(docs, cache_dir, tag):
    """Encode docs; with cache_dir the matrix is stored on disk and reused while the texts stay identical."""
    path = None
    if cache_dir is not None:
        key = hashlib.sha1((tag + "\x00" + "\x00".join(docs)).encode("utf-8")).hexdigest()[:16]
        path = Path(cache_dir) / f"embeddings_{key}.npy"
        if path.exists():
            return np.load(path)
    emb = np.asarray(model.encode(docs, normalize_embeddings=True, show_progress_bar=False), dtype="float32")
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, emb)
    return emb


# ---- loading ------------------------------------------------------------------------
def load(data_dir=None, encoder=None, cache_dir=None):
    """Read both geojson files, build the BM25 index and the embedding matrix.

    data_dir  : folder with the two geojson files. If None: the DATA_DIR environment variable,
                else <repo>/data. Works from any working directory.
    encoder   : any object with .encode(list_of_str, normalize_embeddings=True) and
                .get_embedding_dimension() (or the older .get_sentence_embedding_dimension());
                default is the multilingual MiniLM used in the evaluation.
    cache_dir : optional folder for the embedding cache (add it to .gitignore).
    """
    global items, bm25, model, E
    from rank_bm25 import BM25Okapi
    if encoder is None:
        from sentence_transformers import SentenceTransformer
        encoder = SentenceTransformer(MODEL_NAME)
    model = encoder
    tag = MODEL_NAME if encoder.__class__.__module__.startswith("sentence_transformers") else type(encoder).__name__

    data_dir = Path(data_dir or os.environ.get("DATA_DIR") or DEFAULT_DATA_DIR)
    yt = gpd.read_file(data_dir / YOUTUBE_FILE)
    mp = gpd.read_file(data_dir / MAPILLARY_FILE)
    mp = mp.rename(columns={"district": "stadtteil", "district_nr": "stadtteil_nr"})
    mp["source"] = "mapillary"
    mp["media_type"] = "image"

    df = gpd.GeoDataFrame(pd.concat([yt, mp], ignore_index=True), geometry="geometry", crs="EPSG:4326")
    df["media_type"] = df["media_type"].fillna(df["source"].map({"youtube": "video", "mapillary": "image"}))
    df["captured_at"] = pd.to_datetime(df["captured_at"], utc=True, errors="coerce")
    df["doc"] = (df["title"].fillna("") + " " + df["description"].fillna("")).str.lower().str.strip()
    df["id"] = df["id"].astype(str)

    items = df
    bm25 = BM25Okapi([tok(d) for d in items["doc"]])
    has_text = (items["doc"] != "").values
    dim_fn = getattr(model, "get_embedding_dimension", None) or model.get_sentence_embedding_dimension
    E = np.zeros((len(items), dim_fn()), dtype="float32")
    if has_text.any():
        E[has_text] = _embed(items.loc[has_text, "doc"].tolist(), cache_dir, tag)
    return items


# ---- videos -------------------------------------------------------------------------
def rank_videos(query, lat=None, lon=None, radius_km=None, method="hybrid_weighted",
                n=10, alpha=0.6, k=60, since=None, until=None, months=None, stadtteil=None):
    """Rank videos for a text query and (optionally) a place.

    The text-only methods (bm25, dense, hybrid) ignore the place, exactly as in the evaluation;
    hybrid_rrf and hybrid_weighted need lat, lon and radius_km: videos farther than radius_km are dropped.
    alpha = weight of the topical score in hybrid_weighted; k = constant in RRF's 1/(rank+k).
    stadtteil = optional filter, only videos of this Stadtteil (case-insensitive), applied before scoring.
    """
    _need_loaded()
    if method not in VIDEO_METHODS:
        raise ValueError(f"unknown video method {method!r}; choose from {VIDEO_METHODS}")
    spatial_method = method in ("hybrid_rrf", "hybrid_weighted")
    if spatial_method and (lat is None or lon is None or radius_km is None):
        raise ValueError(f"{method} needs lat, lon and radius_km")

    sparse_scores = bm25.get_scores(tok(query))
    dense_scores = E @ model.encode([query], normalize_embeddings=True)[0]
    df = _time_filter(items[items.media_type == "video"], since, until, months)
    if stadtteil:
        df = df[df["stadtteil"].fillna("").str.lower() == str(stadtteil).lower()]
    df = df.copy()
    if df.empty:
        return pd.DataFrame(columns=["id", "score"])
    df["bm25_s"] = sparse_scores[df.index]      # not called "sparse": that clashes with the pandas .sparse accessor
    df["dense_s"] = dense_scores[df.index]
    df["hybrid"] = 0.5 * mm(df["bm25_s"]) + 0.5 * mm(df["dense_s"])
    if lat is not None and lon is not None:
        df["dist_km"] = haversine_km(lat, lon, df.geometry.y, df.geometry.x)

    if method == "bm25":     s = df["bm25_s"]
    elif method == "dense":  s = df["dense_s"]
    elif method == "hybrid": s = df["hybrid"]
    else:
        df = df[df["dist_km"] <= radius_km].copy()
        if df.empty:
            return pd.DataFrame(columns=["id", "score"])
        df["spatial"] = 1 / (1 + df["dist_km"])
        if method == "hybrid_rrf":
            s = 1 / (df["hybrid"].rank(ascending=False) + k) + 1 / (df["spatial"].rank(ascending=False) + k)
        else:  # hybrid_weighted
            s = alpha * mm(df["hybrid"]) + (1 - alpha) * mm(df["spatial"])

    order = s.sort_values(ascending=False).index[:n]
    out = df.loc[order].copy()
    out["score"] = s.loc[order]
    out["lat"], out["lon"] = out.geometry.y, out.geometry.x
    cols = ["id", "title", "stadtteil", "url", "thumbnail", "captured_at", "lat", "lon",
            "dist_km", "bm25_s", "dense_s", "hybrid", "spatial", "score"]
    return pd.DataFrame(out[[c for c in cols if c in out.columns]])


def video_rank(landmark, method, n=10, alpha=0.6, k=60):
    """Ids of the top videos for one of the 7 evaluated landmarks (used by the evaluation notebook)."""
    lm = LANDMARKS[landmark]
    return rank_videos(lm["text"], lm["lat"], lm["lon"], lm["radius"], method, n, alpha, k)["id"].tolist()


# ---- images -------------------------------------------------------------------------
def rank_images(lat, lon, radius_km, method="distance_only", n=10, w_facing=0.6, fov=60,
                one_per_sequence=None, since=None, until=None, months=None):
    """Rank street-level images around (lat, lon).

    distance_only : closer is better.
    facing        : w_facing * (camera points at the place) + (1 - w_facing) * (closeness).
    one_per_sequence : keep only the best image per Mapillary sequence. None = method default
                       (True for facing, False for distance_only), which is what was evaluated.
    """
    _need_loaded()
    if method not in IMAGE_METHODS:
        raise ValueError(f"unknown image method {method!r}; choose from {IMAGE_METHODS}")
    if one_per_sequence is None:
        one_per_sequence = method == "facing"
    r = radius_km
    df = _time_filter(items[items.media_type == "image"], since, until, months)
    dlat, dlon = r / 111.0, r / (111.0 * np.cos(np.radians(lat)))
    df = df.cx[lon - dlon: lon + dlon, lat - dlat: lat + dlat].copy()      # cheap bbox first
    df["dist_km"] = haversine_km(lat, lon, df.geometry.y, df.geometry.x)
    df = df[df.dist_km <= r].copy()
    if df.empty:
        return pd.DataFrame(columns=["id", "score"])
    if method == "facing":
        df["facing"] = facing_score(df, lat, lon, fov)
        df["score"] = w_facing * df["facing"] + (1 - w_facing) * (1 - df.dist_km / r)
    else:
        df["score"] = 1 / (1 + df.dist_km)
    df = df.sort_values("score", ascending=False)
    if one_per_sequence:
        df = df.drop_duplicates("sequence_id")
    out = df.head(n).copy()
    out["lat"], out["lon"] = out.geometry.y, out.geometry.x
    cols = ["id", "stadtteil", "captured_at", "lat", "lon", "compass_angle", "is_pano", "dist_km",
            "facing", "score", "sequence_id", "thumb_1024_url"]
    return pd.DataFrame(out[[c for c in cols if c in out.columns]])


def image_rank(landmark, method="distance_only", n=10, w_facing=0.6, fov=60, one_per_sequence=None):
    """Ids of the top images for one of the 7 evaluated landmarks (used by the evaluation notebook)."""
    lm = LANDMARKS[landmark]
    return rank_images(lm["lat"], lm["lon"], lm["radius"], method, n, w_facing, fov, one_per_sequence)["id"].tolist()


# ---- entry point for the app ----------------------------------------------------------
def to_records(df):
    """DataFrame -> list of JSON-safe dicts (NaN/NaT -> None, timestamps -> ISO strings)."""
    def clean(v):
        if v is None: return None
        if isinstance(v, pd.Timestamp): return v.isoformat()
        if isinstance(v, np.integer): return int(v)
        if isinstance(v, (np.floating, float)): return None if np.isnan(v) else float(v)
        if isinstance(v, np.bool_): return bool(v)
        if isinstance(v, str): return v
        try:
            if pd.isna(v): return None
        except (TypeError, ValueError):
            pass
        return v
    return [{k: clean(v) for k, v in rec.items()} for rec in df.to_dict("records")]


def run_query(query="", lat=None, lon=None, radius_km=None, media_type="video", method=None, n=10,
              landmark=None, **kwargs):
    """What the app / agent calls: pick the evaluated default method unless one is given, return JSON-safe dicts.

    landmark : optional key of LANDMARKS (e.g. "lamberti"). Fills lat, lon, radius_km (and the query
               text, if none is given) unless you pass them explicitly.
    radius_km: defaults to 0.5 when neither it nor a landmark is given.
    kwargs are passed through (alpha, k, since, until, months, stadtteil for videos;
    w_facing, fov, one_per_sequence for images).
    """
    if media_type not in DEFAULTS:
        raise ValueError("media_type must be 'video' or 'image'")
    if landmark is not None:
        key = str(landmark).strip().lower()
        if key not in LANDMARKS:
            raise ValueError(f"unknown landmark {landmark!r}; choose from {sorted(LANDMARKS)}")
        lm = LANDMARKS[key]
        lat = lm["lat"] if lat is None else lat
        lon = lm["lon"] if lon is None else lon
        radius_km = lm["radius"] if radius_km is None else radius_km
        if not str(query).strip():
            query = lm["text"]
    if radius_km is None:
        radius_km = 0.5
    method = method or DEFAULTS[media_type]["method"]
    if media_type == "video":
        if not str(query).strip():
            raise ValueError("video search needs a query text or a landmark")
        kwargs.setdefault("alpha", DEFAULTS["video"].get("alpha", 0.6))
        df = rank_videos(query, lat, lon, radius_km, method, n, **kwargs)
    else:
        if lat is None or lon is None:
            raise ValueError("image search needs lat and lon (or a landmark)")
        df = rank_images(lat, lon, radius_km, method, n, **kwargs)
    return to_records(df)


def count_media(media_type="image", by=None, top=None):
    _need_loaded()
    d = items[items.media_type == media_type]
    return len(d) if by is None else d[by].value_counts().head(top)