import math
import os
import random
import threading
from datetime import date
from functools import lru_cache
from typing import List, Optional, TypedDict

import neo4j
import requests
from geopy.geocoders import Nominatim
from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_neo4j import GraphCypherQAChain, Neo4jGraph
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel
from shapely.geometry import Point, Polygon, shape
from shapely.ops import transform


class ReadOnlyNeo4jGraph(Neo4jGraph):
    """Runs every query in a READ session, so the database rejects LLM-generated writes."""

    def query(self, query, params=None, session_params=None):
        session_params = {**(session_params or {}), "default_access_mode": neo4j.READ_ACCESS}
        return super().query(query, params, session_params)


graph = ReadOnlyNeo4jGraph(
    url=os.environ["NEO4J_URI"],
    username=os.environ["NEO4J_USER"],
    password=os.environ["NEO4J_PASSWORD"],
)
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
geocoder = Nominatim(user_agent="sis2026-qa-georeferenced-multimedia")
MAPILLARY_TOKEN = os.getenv("MAPILLARY_TOKEN")


# ---------------- State ----------------

class Filter(BaseModel):
    label: str
    district: Optional[str] = None        # Stadtbezirk, e.g. 'Innenstadtring'
    neighbourhood: Optional[str] = None   # Stadtteil, e.g. 'Josef'
    place_name: Optional[str] = None      # street, square or landmark, e.g. 'Aasee'
    radius_m: int = 150
    date_from: Optional[str] = None       # 'YYYY-MM-DD'
    date_to: Optional[str] = None
    months: Optional[List[int]] = None    # e.g. [6,7,8] for summer


class Interpretation(BaseModel):
    action: str                           # 'stats' or 'media'
    media_action: Optional[str] = None    # 'show', 'single' or 'compare'
    media_type: str = "image"             # 'image', 'video' or 'both'
    topic: Optional[str] = None           # search keywords for videos, e.g. 'Lambertikirche Weihnachtsmarkt'
    filters: List[Filter] = []


class AgentState(TypedDict, total=False):
    query: str
    action: str
    media_action: str
    media_type: str
    topic: str
    filters: list
    media: list
    image_results: list
    description: str
    comparison: str
    answer: str


def ask(template: str, **kwargs) -> str:
    chain = ChatPromptTemplate.from_template(template) | llm | StrOutputParser()
    return chain.invoke(kwargs)


# ---------------- Nodes ----------------

def interpret_query(state: AgentState):
    template = """Classify a question about street-level images and YouTube videos of Münster.
    action: 'stats' only for counts/aggregations over the image or video records themselves (how many,
            when, by whom, which camera, which district has most). 'media' if images or videos must be
            shown, or looked at to answer: what a place looks like or what is there, e.g. whether it is
            busy, green, snowy, accessible (ramps, lifts, steps), has bike parking or construction work.
    media_type: 'video' if the question asks for videos, 'both' if it asks for images and videos
                (or for "media"), otherwise 'image'.
    topic: a few search keywords for what the media should show: the place and the subject, without
           words like "show", "video" or "Münster" (e.g. "Lambertikirche Weihnachtsmarkt", "Aasee Sonnenuntergang").
    media_action: 'show' ONLY if the user just wants to see media and asks nothing about it
                  ("show me photos of the Aasee", "videos of the Dom").
                  'single' if the question has to be answered by looking at the media of one
                  place/period: yes/no questions, "is/are/does/how/what ..." (e.g. "is the Hauptbahnhof
                  accessible?", "how busy is the Prinzipalmarkt?"), also when it says "show me".
                  'compare' for two or more places/periods (one filter per group).

    Location filters - set exactly ONE of district, neighbourhood or place_name per filter:
    - district if the question names one of these Stadtbezirke:
      Altstadt, Innenstadtring, Mitte-Nordost, Mitte-Süd, Münster-Hiltrup, Münster-Nord,
      Münster-Ost, Münster-Südost, Münster-West
    - neighbourhood if the question names one of these Stadtteile:
      Aegidii, Buddenturm, Dom, Martini, Überwasser, Bahnhof, Hansaplatz, Josef, Kreuz,
      Mauritz-West, Neutor, Pluggendorf, Schlachthof, Schloss, Hafen, Herz-Jesu, Mauritz-Mitte,
      Rumphorst, Uppenberg, Aaseestadt, Düesberg, Geist, Schützenhof, Amelsbüren, Berg Fidel,
      Hiltrup-Mitte, Hiltrup-Ost, Hiltrup-West, Coerde, Kinderhaus-Ost, Kinderhaus-West, Sprakel,
      Gelmer-Dyckburg, Handorf, Mauritz-Ost, Angelmodde, Gremmendorf-Ost, Gremmendorf-West,
      Wolbeck, Albachten, Gievenbeck, Mecklenbeck, Nienberge, Roxel, Sentrup
      (Dom, Schloss, Hafen and Bahnhof are also landmarks: use neighbourhood only if the question
      says neighbourhood/Stadtteil/district, otherwise use place_name.)
    - place_name for any other named street, square or landmark (e.g. Prinzipalmarkt, Domplatz,
      Hauptbahnhof, Aasee, Lambertikirche), as it is called in Münster
      ("train station" / "main station" = Hauptbahnhof).
      radius_m (only used if the place has no outline in OpenStreetMap): ~100 for a building,
      150-300 for a street or square, ~700 for the Aasee.

    Time filters:
    - Months: summer = [6,7,8], winter = [12,1,2], Christmas market = [11,12].
      A season alone means ONLY months, in any year: leave date_from and date_to empty.
    - Set date_from/date_to only if the question names a year or period
      (e.g. "in 2015", "before 2018", "last 2 years"). Today is {today}.
    Question: {query}"""

    chain = ChatPromptTemplate.from_template(template) | llm.with_structured_output(Interpretation)
    result = chain.invoke({"query": state["query"], "today": date.today().isoformat()})
    filters = result.filters or [Filter(label="all")]
    print("action:", result.action, result.media_action)
    return {
        "action": result.action,
        "media_action": result.media_action or "single",
        "media_type": result.media_type if result.media_type in ("image", "video", "both") else "image",
        "topic": (result.topic or "").strip(),
        "filters": [f.model_dump() | {"latitude": None, "longitude": None, "outline": None} for f in filters],
    }


CYPHER_PROMPT = PromptTemplate.from_template("""Write one read-only Cypher query for Neo4j 5 that answers the question.
Use only the node labels, relationships and properties in the schema.

Schema:
{schema}

Notes:
- Two kinds of media: (:Image) = Mapillary street-level photos, (:Video) = YouTube videos.
  "images"/"photos" means Image, "videos" means Video, "media"/"items" without a type means both.
- (:Image|Video)-[:IN]->(:Neighbourhood)-[:PART_OF]->(:District)-[:PART_OF]->(:City {{name: 'Münster'}})
- (:Image|Video)-[:HAS_LOCATION]->(:Location) with a `point` property.
- Neighbourhood = Stadtteil (e.g. 'Josef', 'Hiltrup-Mitte'); District = Stadtbezirk (e.g. 'Innenstadtring').
  Match names case-insensitively: toLower(n.name) = toLower('...').
- captured_at is a DateTime on both: use i.captured_at.year, i.captured_at.month, date(i.captured_at).
- Other Image properties: creator, make, model, camera_type, is_pano, sequence_id, traffic_signs (list of strings).
- Other Video properties: title, description, url, thumbnail, duration (a Duration: v.duration.seconds),
  date_is_recording_date (if false, captured_at is the upload date, not the recording date).
  Search video topics with toLower(v.title) CONTAINS '...' OR toLower(v.description) CONTAINS '...'.
- Return named columns, e.g. RETURN count(i) AS images.

Examples:
Question: How many images are there in Gievenbeck?
Cypher: MATCH (i:Image)-[:IN]->(n:Neighbourhood) WHERE toLower(n.name) = 'gievenbeck' RETURN count(i) AS images
Question: How many images were taken per year in the Altstadt?
Cypher: MATCH (i:Image)-[:IN]->(:Neighbourhood)-[:PART_OF]->(d:District) WHERE toLower(d.name) = 'altstadt' RETURN i.captured_at.year AS year, count(i) AS images ORDER BY year
Question: Which district has the most images?
Cypher: MATCH (i:Image)-[:IN]->(:Neighbourhood)-[:PART_OF]->(d:District) RETURN d.name AS district, count(i) AS images ORDER BY images DESC LIMIT 1
Question: How many videos are there per district?
Cypher: MATCH (v:Video)-[:IN]->(:Neighbourhood)-[:PART_OF]->(d:District) RETURN d.name AS district, count(v) AS videos ORDER BY videos DESC
Question: Which videos in the Altstadt are about the Christmas market?
Cypher: MATCH (v:Video)-[:IN]->(:Neighbourhood)-[:PART_OF]->(d:District) WHERE toLower(d.name) = 'altstadt' AND (toLower(v.title) CONTAINS 'weihnachtsmarkt' OR toLower(v.title) CONTAINS 'christmas market' OR toLower(v.description) CONTAINS 'weihnachtsmarkt') RETURN v.title AS title, v.url AS url, date(v.captured_at) AS date
Question: How many images and videos are there in Josef?
Cypher: MATCH (m)-[:IN]->(n:Neighbourhood) WHERE (m:Image OR m:Video) AND toLower(n.name) = 'josef' RETURN labels(m)[0] AS type, count(m) AS items

Return only the Cypher query, without explanations or code fences.
Question: {question}""")

# The graph runs queries in READ sessions, so LLM-written Cypher cannot change the data.
cypher_chain = GraphCypherQAChain.from_llm(
    llm=llm, graph=graph, cypher_prompt=CYPHER_PROMPT, validate_cypher=True,
    top_k=50, verbose=True, allow_dangerous_requests=True,
)


def calculating(state: AgentState):
    return {"answer": cypher_chain.invoke({"query": state["query"]})["result"]}


@lru_cache(maxsize=256)
def geocode(place: str):
    """Centre and OpenStreetMap outline (GeoJSON) of a place in Münster, or (None, None, None).

    The outline is a polygon for buildings, squares and lakes, a line for streets and a point
    for places OSM only knows as a single node.
    """
    try:
        location = geocoder.geocode(f"{place}, Münster", geometry="geojson",
                                    viewbox=[(51.84, 7.47), (52.06, 7.78)], bounded=True, timeout=5)
        if location:
            return location.latitude, location.longitude, location.raw.get("geojson")
    except Exception as e:
        print("geocoding failed:", e)
    return None, None, None


def geocode_place(state: AgentState):
    filters = []
    for f in state["filters"]:
        if f["place_name"]:
            f["latitude"], f["longitude"], f["outline"] = geocode(f["place_name"])
            kind = f["outline"]["type"] if f["outline"] else "no outline"
            print(f"geocoded {f['place_name']} -> {f['latitude']}, {f['longitude']} ({kind})")
        filters.append(f)
    return {"filters": filters}


# Non-spatial filters plus an optional bounding box; distance to the outline and the
# view direction are checked in Python, since Neo4j has no polygon functions.
CANDIDATE_QUERY = """
MATCH (i:Image)-[:IN]->(n:Neighbourhood)-[:PART_OF]->(d:District)
MATCH (i)-[:HAS_LOCATION]->(l:Location)
WHERE ($district IS NULL OR toLower(d.name) = toLower($district))
  AND ($neighbourhood IS NULL OR toLower(n.name) = toLower($neighbourhood))
  AND ($south IS NULL OR point.withinBBox(l.point, point({latitude: $south, longitude: $west}),
                                                   point({latitude: $north, longitude: $east})))
  AND ($date_from IS NULL OR date(i.captured_at) >= date($date_from))
  AND ($date_to IS NULL OR date(i.captured_at) <= date($date_to))
  AND ($months IS NULL OR i.captured_at.month IN $months)
WITH i, n, d, l ORDER BY rand() LIMIT $limit
RETURN i.id AS id, toString(i.captured_at) AS date, n.name AS neighbourhood, d.name AS district,
       i.thumb_1024_url AS url, i.compass_angle AS compass_angle, coalesce(i.is_pano, false) AS is_pano,
       i.sequence_id AS sequence_id, l.latitude AS lat, l.longitude AS lon
"""

MAX_CANDIDATES = 10000   # safety cap; the Aasee bounding box holds ~4000 images
MAX_OFF_ANGLE = 60      # a ~120° wide view cone; phone cameras see ~65-75°
VIEW_RANGE_M = 150      # how far the view cone reaches
OUTLINE_BUFFER_M = 50   # images this close to a polygon or street line count as "at" the place
IMAGES_PER_GROUP = 4

# Local metric coordinates around Münster (equirectangular, <1% error at city scale).
LAT0, LON0 = 51.96, 7.63
M_PER_DEG_LAT = 111_320
M_PER_DEG_LON = 111_320 * math.cos(math.radians(LAT0))


def to_metres(lon, lat, z=None):
    return (lon - LON0) * M_PER_DEG_LON, (lat - LAT0) * M_PER_DEG_LAT


def view_cone(camera: Point, compass_angle: float) -> Polygon:
    """Sector the camera sees: ±MAX_OFF_ANGLE around the compass angle, VIEW_RANGE_M deep."""
    arc = []
    for step in range(-MAX_OFF_ANGLE, MAX_OFF_ANGLE + 1, 10):
        a = math.radians(compass_angle + step)   # 0 = north, 90 = east
        arc.append((camera.x + VIEW_RANGE_M * math.sin(a), camera.y + VIEW_RANGE_M * math.cos(a)))
    return Polygon([(camera.x, camera.y), *arc])


def faces_outline(img: dict, camera: Point, dist: float, outline) -> bool:
    """Whether the place is likely in the photo: panorama, standing on/at it, or it lies in the view cone.
    A compass angle of exactly 0 almost always means "unknown"."""
    if img["is_pano"] or dist < 15:
        return True
    angle = img.get("compass_angle")
    if not angle:
        return False
    return view_cone(camera, angle).intersects(outline)


def pick_images(rows: list, outline, max_dist: float) -> list:
    """One image per sequence, preferring images that face the place, then IMAGES_PER_GROUP of those.
    Random otherwise, so the results are not consecutive frames of one drive."""
    candidates = []
    for img in rows:
        if outline is None:
            img["faces_place"] = None
        else:
            camera = Point(to_metres(img["lon"], img["lat"]))
            dist = outline.distance(camera)
            if dist > max_dist:
                continue
            img["faces_place"] = faces_outline(img, camera, dist, outline)
        candidates.append(img)

    random.shuffle(candidates)
    candidates.sort(key=lambda img: img["faces_place"] is False)   # stable: facing first, else random
    per_sequence = {}
    for img in candidates:
        per_sequence.setdefault(img["sequence_id"], img)
    picked = list(per_sequence.values())[:IMAGES_PER_GROUP]   # dicts keep insertion order
    for img in picked:
        for key in ("lat", "lon", "sequence_id"):
            img.pop(key, None)
    return sorted(picked, key=lambda img: img["date"])


def spatial_filter(f: dict):
    """Outline in metres, maximum distance to it, and a lat/lon bounding box for the candidate query."""
    if f.get("outline"):
        outline = transform(to_metres, shape(f["outline"]))
        max_dist = f["radius_m"] if outline.geom_type == "Point" else OUTLINE_BUFFER_M
    elif f["latitude"] is not None:
        outline = Point(to_metres(f["longitude"], f["latitude"]))
        max_dist = f["radius_m"]
    else:
        return None, None, {"south": None, "west": None, "north": None, "east": None}
    minx, miny, maxx, maxy = outline.bounds
    bbox = {"south": (miny - max_dist) / M_PER_DEG_LAT + LAT0, "west": (minx - max_dist) / M_PER_DEG_LON + LON0,
            "north": (maxy + max_dist) / M_PER_DEG_LAT + LAT0, "east": (maxx + max_dist) / M_PER_DEG_LON + LON0}
    return outline, max_dist, bbox

COMPASS = ["north", "north-east", "east", "south-east", "south", "south-west", "west", "north-west"]


def photo_caption(img: dict, place: Optional[str]) -> str:
    """Short text put before each photo so the vision model knows when and where it looks."""
    caption = f"Photo from {img['date'][:10]}"
    if img.get("is_pano"):
        caption += ", 360° panorama"
    elif img.get("compass_angle"):
        angle = img["compass_angle"]
        caption += f", camera facing {COMPASS[round(angle / 45) % 8]} ({angle:.0f}°)"
    if place and img.get("faces_place") is not None:
        caption += f", {place} should be in view" if img["faces_place"] else f", {place} is probably not in view"
    return caption + ":"


def fresh_url(image: dict) -> Optional[str]:
    """Mapillary thumbnail URLs are signed and expire; ask the API for a new one if we can."""
    if not MAPILLARY_TOKEN:
        return image["url"]
    try:
        r = requests.get(f"https://graph.mapillary.com/{image['id']}",
                         params={"fields": "thumb_1024_url"},
                         headers={"Authorization": f"OAuth {MAPILLARY_TOKEN}"}, timeout=10)
        r.raise_for_status()
        return r.json().get("thumb_1024_url") or image["url"]
    except Exception as e:
        print("mapillary url refresh failed:", e)
        return image["url"]


# There are only a few hundred videos, so the spatial check is done in Python on all of them.
VIDEO_QUERY = """
MATCH (v:Video)-[:IN]->(n:Neighbourhood)-[:PART_OF]->(d:District)
MATCH (v)-[:HAS_LOCATION]->(l:Location)
WHERE ($district IS NULL OR toLower(d.name) = toLower($district))
  AND ($neighbourhood IS NULL OR toLower(n.name) = toLower($neighbourhood))
  AND ($date_from IS NULL OR date(v.captured_at) >= date($date_from))
  AND ($date_to IS NULL OR date(v.captured_at) <= date($date_to))
  AND ($months IS NULL OR v.captured_at.month IN $months)
RETURN v.id AS id, v.title AS title, v.description AS description, v.url AS url,
       v.thumbnail AS thumbnail, toString(v.captured_at) AS date,
       v.date_is_recording_date AS date_is_recording_date, v.duration.seconds AS duration_s,
       n.name AS neighbourhood, d.name AS district, l.latitude AS lat, l.longitude AS lon
"""

# Video geotags are usually the place the uploader named, not where the camera stood,
# so they get a wider buffer than photos and can also match by name.
VIDEO_BUFFER_M = 500
VIDEOS_PER_GROUP = 5

_ranking = None
_ranking_lock = threading.Lock()


def get_ranking():
    """The ranking module, loaded on the first video question (reads the geojson files, builds the
    BM25 index and the embeddings; the first load downloads the embedding model)."""
    global _ranking
    if _ranking is None:
        with _ranking_lock:
            if _ranking is None:
                import ranking
                ranking.load()          # data folder: DATA_DIR env var, else <repo>/data
                _ranking = ranking
    return _ranking


def rank_videos(rows: list, text: str, f: dict, outline) -> list:
    """Order the Neo4j candidates with the evaluated ranking (ranking.py): topic (BM25 + embeddings)
    combined with distance to the place (hybrid_weighted), or topic only when there is no place."""
    ranking = get_ranking()
    if f["latitude"] is not None:
        # radius: the place's extent plus the buffer for imprecise video geotags
        minx, miny, maxx, maxy = outline.bounds
        radius_km = (math.hypot(maxx - minx, maxy - miny) / 2 + max(f["radius_m"], VIDEO_BUFFER_M)) / 1000
        ranked = ranking.rank_videos(text, f["latitude"], f["longitude"], radius_km,
                                     method=ranking.DEFAULTS["video"]["method"],
                                     alpha=ranking.DEFAULTS["video"]["alpha"], n=len(ranking.items))
    else:
        ranked = ranking.rank_videos(text, method="hybrid", n=len(ranking.items))
    by_id = {v["id"]: v for v in rows}
    videos = []
    for vid, score in zip(ranked["id"], ranked["score"]):
        if vid in by_id:                       # only candidates that pass the district/time filters
            v = by_id[vid]
            v["score"] = round(float(score), 3)
            videos.append(v)
            if len(videos) == VIDEOS_PER_GROUP:
                break
    for v in videos:
        v.pop("lat", None)
        v.pop("lon", None)
    return videos


def pick_videos(rows: list, place: Optional[str], outline) -> list:
    """Fallback if the ranking cannot be loaded: videos at or near the place (or mentioning it by
    name), closest first; random within an area."""
    picked = []
    for v in rows:
        dist = None
        if outline is not None:
            dist = outline.distance(Point(to_metres(v["lon"], v["lat"])))
            text = f"{v['title']} {v['description'] or ''}".lower()
            if dist > VIDEO_BUFFER_M and not (place and place.lower() in text):
                continue
        picked.append((dist if dist is not None else random.random(), v))
    picked.sort(key=lambda pair: pair[0])
    videos = [v for _, v in picked[:VIDEOS_PER_GROUP]]
    for v in videos:
        v.pop("lat"); v.pop("lon")
    return sorted(videos, key=lambda v: v["date"])


def retrieve_media(state: AgentState):
    media_type = state.get("media_type", "image")
    media = []
    for f in state["filters"]:
        outline, max_dist, bbox = spatial_filter(f)
        params = {
            "district": f["district"], "neighbourhood": f["neighbourhood"], **bbox,
            "date_from": f["date_from"], "date_to": f["date_to"], "months": f["months"],
            "limit": MAX_CANDIDATES,
        }
        images, videos = [], []
        if media_type in ("image", "both"):
            rows = graph.query(CANDIDATE_QUERY, params)
            images = pick_images(rows, outline, max_dist)
            for img in images:
                img["url"] = fresh_url(img)
            print(f"{f['label']}: {len(images)} of {len(rows)} image candidates", params, f"max_dist={max_dist}")
        if media_type in ("video", "both"):
            rows = graph.query(VIDEO_QUERY, {k: v for k, v in params.items() if k not in bbox and k != "limit"})
            text = state.get("topic") or f["place_name"] or state["query"]
            try:
                videos = rank_videos(rows, text, f, outline)
            except Exception as e:
                print("video ranking failed, falling back to distance:", e)
                videos = pick_videos(rows, f["place_name"], outline)
            print(f"{f['label']}: {len(videos)} of {len(rows)} video candidates, ranked for {text!r}")
        media.append({"label": f["label"], "place_name": f["place_name"], "images": images, "videos": videos})
    return {"media": media}


def video_caption(video: dict) -> str:
    """Title, date and a bit of the description; the thumbnail follows as an image."""
    kind = "recorded" if video.get("date_is_recording_date") else "uploaded"
    caption = f"YouTube video '{video['title']}', {kind} {video['date'][:10]}"
    if video.get("description"):
        caption += f". Description: {video['description'][:300]}"
    return caption + ". Thumbnail:"


def analyze_images(state: AgentState):
    results = []
    for group in state["media"]:
        videos = group.get("videos", [])
        if not group["images"] and not videos:
            results.append(f"{group['label']}: no images or videos found.")
            continue
        content = [{"type": "text", "text": (
            f"Photos and video thumbnails of {group['label']}. Question: {state['query']}\n"
            "Answer only from what is visible in them (and the video titles/descriptions), not from "
            "general knowledge. Name the concrete evidence, e.g. 'photo 2 shows a ramp at the entrance'. "
            "If the media do not show what the question asks about, say so plainly.")}]
        for img in group["images"]:
            content.append({"type": "text", "text": photo_caption(img, group.get("place_name"))})
            content.append({"type": "image_url", "image_url": {"url": img["url"]}})
        for video in videos:
            content.append({"type": "text", "text": video_caption(video)})
            content.append({"type": "image_url", "image_url": {"url": video["thumbnail"]}})
        try:
            response = llm.invoke([HumanMessage(content=content)])
            results.append(f"{group['label']}: {response.text}")
        except Exception as e:  # e.g. an expired image URL the model cannot download
            print(f"image analysis failed for {group['label']}:", e)
            results.append(f"{group['label']}: the media could not be analyzed.")
    return {"image_results": results}


def describe_media(state: AgentState):
    description = ask("Summarize what these photo and video analyses show with respect to the question.\n"
                      "Question: {q}\n\n{a}",
                      q=state["query"], a="\n\n".join(state["image_results"]))
    return {"description": description}


def compare_media(state: AgentState):
    comparison = ask("Compare these groups with respect to the question.\nQuestion: {q}\n\n{a}",
                     q=state["query"], a="\n\n".join(state["image_results"]))
    return {"comparison": comparison}


def verbalize_results(state: AgentState):
    if state["media_action"] == "show":
        context = []
        for g in state["media"]:
            videos = g.get("videos", [])
            line = f"{g['label']}: {len(g['images'])} images and {len(videos)} videos found and shown to the user"
            if videos:
                line += ". Videos: " + "; ".join(v["title"] for v in videos)
            context.append(line)
    elif state["media_action"] == "compare":
        context = state["comparison"]
    else:
        context = state["description"]
    answer = ask("Answer the question based only on the context, which describes the photos and videos shown "
                 "to the user. Do not add general knowledge about the place. If the context cannot answer the "
                 "question, say what the media do and do not show.\nContext: {c}\nQuestion: {q}",
                 c=context, q=state["query"])
    return {"answer": answer}


# ---------------- Routing ----------------

def select_action(state: AgentState):
    if state["action"] == "stats":
        return "stats_action"
    if any(f["place_name"] for f in state["filters"]):
        return "geocode_action"      # a named place needs coordinates first
    return "area_action"             # district / neighbourhood / time only


def select_media_action(state: AgentState):
    return "show_action" if state["media_action"] == "show" else "analyze_action"


def select_compare_action(state: AgentState):
    return "compare_action" if state["media_action"] == "compare" else "single_action"


# ---------------- Workflow ----------------

workflow = StateGraph(AgentState)
workflow.add_node("interpret_query", interpret_query)
workflow.add_node("calculating", calculating)
workflow.add_node("geocode_place", geocode_place)
workflow.add_node("retrieve_media", retrieve_media)
workflow.add_node("analyze_images", analyze_images)
workflow.add_node("describe_media", describe_media)
workflow.add_node("compare_media", compare_media)
workflow.add_node("verbalize_results", verbalize_results)

workflow.add_edge(START, "interpret_query")
workflow.add_conditional_edges("interpret_query", select_action,
                               {"stats_action": "calculating",
                                "geocode_action": "geocode_place",
                                "area_action": "retrieve_media"})
workflow.add_edge("calculating", END)
workflow.add_edge("geocode_place", "retrieve_media")
workflow.add_conditional_edges("retrieve_media", select_media_action,
                               {"show_action": "verbalize_results", "analyze_action": "analyze_images"})
workflow.add_conditional_edges("analyze_images", select_compare_action,
                               {"compare_action": "compare_media", "single_action": "describe_media"})
workflow.add_edge("describe_media", "verbalize_results")
workflow.add_edge("compare_media", "verbalize_results")
workflow.add_edge("verbalize_results", END)

compiled_graph = workflow.compile()