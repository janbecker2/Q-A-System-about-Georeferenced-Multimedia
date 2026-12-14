"""Behaviour tests for backend/ranking.py on a tiny synthetic dataset (no real data, no model download).

Run from the repo root:  pytest backend/tests
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
import pytest
from shapely.geometry import Point

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ranking  # noqa: E402


class FakeEncoder:
    """Deterministic bag-of-hashed-words embeddings, so texts sharing words are similar."""
    dim = 64

    def get_sentence_embedding_dimension(self):
        return self.dim

    def encode(self, texts, normalize_embeddings=True, show_progress_bar=False):
        out = np.zeros((len(texts), self.dim), dtype="float32")
        for i, t in enumerate(texts):
            for w in ranking.tok(t):
                out[i, sum(ord(c) * (j + 1) for j, c in enumerate(w)) % self.dim] += 1
        n = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(n == 0, 1, n)


@pytest.fixture(scope="module")
def loaded(tmp_path_factory):
    d = tmp_path_factory.mktemp("data")
    rng = np.random.default_rng(0)
    lam = ranking.LANDMARKS["lamberti"]
    titles = ["Lambertikirche Münster Führung", "Kajaktour Werse", "St. Lamberti Turm Käfige",
              "Aasee Sonnenuntergang", "Weihnachtsmarkt Prinzipalmarkt", "Dom Münster innen"]
    vid = []
    for i in range(30):
        vid.append(dict(id=f"v{i}", title=titles[i % len(titles)], description="video number %d" % i,
                        url=f"https://example.org/{i}", thumbnail="", stadtteil="Mitte", source="youtube",
                        captured_at="2022-0%d-15T12:00:00Z" % (1 + i % 9),
                        geometry=Point(lam["lon"] + rng.normal(0, 0.004), lam["lat"] + rng.normal(0, 0.003))))
    img = []
    for i in range(60):
        img.append(dict(id=str(768737026148754 + i), sequence_id=f"s{i // 4}", compass_angle=float(rng.uniform(0, 360)),
                        is_pano=bool(i % 15 == 0), thumb_1024_url="", district="Mitte", district_nr=1,
                        captured_at="2023-05-%02dT10:00:00Z" % (1 + i % 28),
                        geometry=Point(lam["lon"] + rng.normal(0, 0.002), lam["lat"] + rng.normal(0, 0.0015))))
    gpd.GeoDataFrame(vid, crs="EPSG:4326").to_file(d / ranking.YOUTUBE_FILE, driver="GeoJSON")
    gpd.GeoDataFrame(img, crs="EPSG:4326").to_file(d / ranking.MAPILLARY_FILE, driver="GeoJSON")
    ranking.load(d, encoder=FakeEncoder(), cache_dir=d / "cache")
    return d


def test_ids_are_strings_and_index_is_aligned(loaded):
    assert ranking.items["id"].map(type).eq(str).all()
    assert (ranking.items.index == np.arange(len(ranking.items))).all()
    assert ranking.E.shape[0] == len(ranking.items)
    img = ranking.items.media_type == "image"
    assert not ranking.E[img.values].any()          # images have no text -> all-zero embedding


@pytest.mark.parametrize("method", ranking.VIDEO_METHODS)
def test_video_methods_return_sorted_top_n(loaded, method):
    lam = ranking.LANDMARKS["lamberti"]
    df = ranking.rank_videos(lam["text"], lam["lat"], lam["lon"], lam["radius"], method, n=10)
    assert 0 < len(df) <= 10
    assert df["score"].is_monotonic_decreasing
    assert df["id"].is_unique


def test_text_query_finds_matching_titles(loaded):
    df = ranking.rank_videos("lambertikirche lamberti", method="bm25", n=5)
    assert df["title"].str.contains("Lamberti", case=False).all()


def test_spatial_methods_respect_radius_and_need_a_place(loaded):
    lam = ranking.LANDMARKS["lamberti"]
    df = ranking.rank_videos("lamberti", lam["lat"], lam["lon"], 0.2, "hybrid_weighted", n=50)
    assert (df["dist_km"] <= 0.2).all()
    with pytest.raises(ValueError):
        ranking.rank_videos("lamberti", method="hybrid_rrf")
    with pytest.raises(ValueError):
        ranking.rank_videos("lamberti", method="nope")


def test_images_distance_and_facing(loaded):
    lam = ranking.LANDMARKS["lamberti"]
    d = ranking.rank_images(lam["lat"], lam["lon"], 0.2, "distance_only", n=10)
    assert d["dist_km"].is_monotonic_increasing and (d["dist_km"] <= 0.2).all()
    f = ranking.rank_images(lam["lat"], lam["lon"], 0.2, "facing", n=10)
    assert f["sequence_id"].is_unique                  # one per sequence is the facing default
    assert f["facing"].between(0, 1).all()
    assert ranking.rank_images(lam["lat"], lam["lon"], 0.2, "distance_only", one_per_sequence=True)["sequence_id"].is_unique


def test_time_filter(loaded):
    lam = ranking.LANDMARKS["lamberti"]
    df = ranking.rank_images(lam["lat"], lam["lon"], 0.5, "distance_only", n=100, months=[5])
    assert len(df) > 0 and pd.to_datetime(df["captured_at"], utc=True).dt.month.eq(5).all()


def test_empty_results_do_not_crash(loaded):
    assert ranking.rank_images(0.0, 0.0, 0.1).empty
    assert ranking.rank_videos("x", 0.0, 0.0, 0.1, "hybrid_rrf").empty
    assert ranking.run_query(lat=0.0, lon=0.0, radius_km=0.1, media_type="image") == []


def test_run_query_is_json_safe_and_uses_defaults(loaded):
    lam = ranking.LANDMARKS["lamberti"]
    v = ranking.run_query("lamberti", lam["lat"], lam["lon"], 0.3, media_type="video")
    i = ranking.run_query(lat=lam["lat"], lon=lam["lon"], radius_km=0.3, media_type="image")
    json.dumps(v); json.dumps(i)                       # must not raise (no NaN / Timestamp / numpy types)
    assert v and i
    with pytest.raises(ValueError):
        ranking.run_query("", media_type="video")
    with pytest.raises(ValueError):
        ranking.run_query(media_type="image")


def test_embedding_cache_is_reused(loaded):
    assert list((loaded / "cache").glob("embeddings_*.npy"))
