import os
from datetime import date
from functools import lru_cache
from typing import List, Optional, TypedDict

from geopy.geocoders import Nominatim
from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_neo4j import GraphCypherQAChain, Neo4jGraph
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

graph = Neo4jGraph(
    url=os.environ["NEO4J_URI"],
    username=os.environ["NEO4J_USER"],
    password=os.environ["NEO4J_PASSWORD"],
)
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
geocoder = Nominatim(user_agent="sis2026-qa-georeferenced-multimedia")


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
    filters: List[Filter] = []


class AgentState(TypedDict, total=False):
    query: str
    action: str
    media_action: str
    filters: list
    media: list
    image_results: list
    comparison: str
    answer: str


def ask(template: str, **kwargs) -> str:
    chain = ChatPromptTemplate.from_template(template) | llm | StrOutputParser()
    return chain.invoke(kwargs)


# ---------------- Nodes ----------------

def interpret_query(state: AgentState):
    template = """Classify a question about street-level images of Münster.
    action: 'stats' for counts/aggregations, 'media' if images must be shown or looked at.
    media_action: 'show' (just show images), 'single' (describe one place/period),
                  'compare' (two or more places/periods; one filter per group).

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
      Hauptbahnhof, Aasee, Lambertikirche), as it is called in Münster.
      radius_m: ~100 for a building, 150-300 for a street or square, ~700 for the Aasee.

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
        "filters": [f.model_dump() | {"latitude": None, "longitude": None} for f in filters],
    }


def calculating(state: AgentState):
    chain = GraphCypherQAChain.from_llm(llm=llm, graph=graph, verbose=True, allow_dangerous_requests=True)
    return {"answer": chain.invoke({"query": state["query"]})["result"]}


@lru_cache(maxsize=256)
def geocode(place: str):
    """Coordinates of a place in Münster via OpenStreetMap, or (None, None)."""
    try:
        location = geocoder.geocode(f"{place}, Münster",
                                    viewbox=[(51.84, 7.47), (52.06, 7.78)], bounded=True, timeout=5)
        if location:
            return location.latitude, location.longitude
    except Exception as e:
        print("geocoding failed:", e)
    return None, None


def geocode_place(state: AgentState):
    filters = []
    for f in state["filters"]:
        if f["place_name"]:
            f["latitude"], f["longitude"] = geocode(f["place_name"])
            print(f"geocoded {f['place_name']} -> {f['latitude']}, {f['longitude']}")
        filters.append(f)
    return {"filters": filters}


IMAGE_QUERY = """
MATCH (i:Image)-[:IN]->(n:Neighbourhood)-[:PART_OF]->(d:District)
MATCH (i)-[:HAS_LOCATION]->(l:Location)
WITH i, n, d, CASE WHEN $lat IS NULL THEN null
                   ELSE point.distance(l.point, point({latitude: $lat, longitude: $lon})) END AS dist
WHERE ($district IS NULL OR toLower(d.name) = toLower($district))
  AND ($neighbourhood IS NULL OR toLower(n.name) = toLower($neighbourhood))
  AND ($lat IS NULL OR dist <= $radius)
  AND ($date_from IS NULL OR date(i.captured_at) >= date($date_from))
  AND ($date_to IS NULL OR date(i.captured_at) <= date($date_to))
  AND ($months IS NULL OR i.captured_at.month IN $months)
RETURN i.id AS id, toString(i.captured_at) AS date, n.name AS neighbourhood, d.name AS district,
       i.thumb_1024_url AS url
ORDER BY coalesce(dist, 0), i.captured_at DESC
LIMIT 4
"""


def retrieve_media(state: AgentState):
    media = []
    for f in state["filters"]:
        params = {
            "district": f["district"], "neighbourhood": f["neighbourhood"],
            "lat": f["latitude"], "lon": f["longitude"], "radius": f["radius_m"],
            "date_from": f["date_from"], "date_to": f["date_to"], "months": f["months"],
        }
        images = graph.query(IMAGE_QUERY, params)
        print(f"{f['label']}: {len(images)} images", params)
        media.append({"label": f["label"], "images": images})
    return {"media": media}


def analyze_images(state: AgentState):
    results = []
    for group in state["media"]:
        if not group["images"]:
            results.append(f"{group['label']}: no images found.")
            continue
        content = [{"type": "text", "text": f"Photos of {group['label']}. Answer: {state['query']}"}]
        for img in group["images"]:
            content.append({"type": "text", "text": f"Photo from {img['date'][:10]}:"})
            content.append({"type": "image_url", "image_url": {"url": img["url"]}})
        response = llm.invoke([HumanMessage(content=content)])
        results.append(f"{group['label']}: {response.text}")
    return {"image_results": results}


def compare_media(state: AgentState):
    comparison = ask("Compare these groups with respect to the question.\nQuestion: {q}\n\n{a}",
                     q=state["query"], a="\n\n".join(state["image_results"]))
    return {"comparison": comparison}


def verbalize_results(state: AgentState):
    if state["media_action"] == "show":
        context = [f"{g['label']}: {len(g['images'])} images found" for g in state["media"]]
    elif state["media_action"] == "compare":
        context = state["comparison"]
    else:
        context = state["image_results"]
    answer = ask("Answer the question based only on the context.\nContext: {c}\nQuestion: {q}",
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
                               {"compare_action": "compare_media", "single_action": "verbalize_results"})
workflow.add_edge("compare_media", "verbalize_results")
workflow.add_edge("verbalize_results", END)

compiled_graph = workflow.compile()