"""
Load YouTube videos from a GeoJSON file into Neo4j.

Graph model (same area hierarchy as load_mapillary.py):
    (:Video)-[:HAS_LOCATION]->(:Location)
    (:Video)-[:IN]->(:Neighbourhood)-[:PART_OF]->(:District)-[:PART_OF]->(:City)

Mapping of GeoJSON properties:
    stadtteil / stadtteil_nr -> Neighbourhood  (e.g. "Dom")
    stadtbezirk              -> District, "1 Altstadt" is split into nr "1" and name "Altstadt"
    (fixed)                  -> City "Münster"

Usage:
    pip install neo4j
    NEO4J_URI=bolt://localhost:7687 NEO4J_USER=neo4j NEO4J_PASSWORD=password123 \
        python load_youtube.py youtube_muenster_stadtteile_filtered.geojson

The script uses MERGE everywhere, so it is safe to run it more than once.
"""

import json
import os
import sys

from neo4j import GraphDatabase

CITY = "Münster"

SCHEMA = [
    "CREATE CONSTRAINT video_id IF NOT EXISTS FOR (v:Video) REQUIRE v.id IS UNIQUE",
    "CREATE CONSTRAINT neighbourhood_name IF NOT EXISTS FOR (n:Neighbourhood) REQUIRE n.name IS UNIQUE",
    "CREATE CONSTRAINT district_name IF NOT EXISTS FOR (d:District) REQUIRE d.name IS UNIQUE",
    "CREATE CONSTRAINT city_name IF NOT EXISTS FOR (c:City) REQUIRE c.name IS UNIQUE",
    "CREATE CONSTRAINT location_lonlat IF NOT EXISTS FOR (l:Location) REQUIRE (l.longitude, l.latitude) IS UNIQUE",
    "CREATE POINT INDEX location_point IF NOT EXISTS FOR (l:Location) ON (l.point)",
    "CREATE INDEX video_captured_at IF NOT EXISTS FOR (v:Video) ON (v.captured_at)",
]

HIERARCHY_QUERY = """
MERGE (c:City {name: $city})
WITH c
UNWIND $rows AS r
MERGE (d:District {name: r.district})
  SET d.nr = r.district_nr
MERGE (d)-[:PART_OF]->(c)
MERGE (n:Neighbourhood {name: r.neighbourhood})
  SET n.nr = r.neighbourhood_nr
MERGE (n)-[:PART_OF]->(d)
"""

VIDEO_QUERY = """
UNWIND $rows AS r
MERGE (v:Video {id: r.id})
  SET v += r.props,
      v.captured_at = datetime(r.captured_at),
      v.duration = CASE WHEN r.duration IS NULL THEN null ELSE duration(r.duration) END,
      v.source = 'youtube'
MERGE (l:Location {longitude: r.lon, latitude: r.lat})
  ON CREATE SET l.point = point({longitude: r.lon, latitude: r.lat})
MERGE (v)-[:HAS_LOCATION]->(l)
WITH v, r
MATCH (n:Neighbourhood {name: r.neighbourhood})
MERGE (v)-[:IN]->(n)
"""


def split_district(value):
    """'1 Altstadt' -> ('1', 'Altstadt')"""
    nr, _, name = value.partition(" ")
    return (nr, name) if nr.isdigit() and name else (None, value)


def video_row(feature):
    p = feature["properties"]
    lon, lat = feature["geometry"]["coordinates"][:2]
    return {
        "id": p["id"],
        "lon": float(lon),
        "lat": float(lat),
        "captured_at": p["captured_at"],
        "duration": p.get("duration"),
        "neighbourhood": p["stadtteil"],
        "props": {
            "title": p.get("title"),
            "description": p.get("description"),
            "url": p.get("url"),
            "thumbnail": p.get("thumbnail"),
            "media_type": p.get("media_type"),
            # False means captured_at is the upload date, not the recording date.
            "date_is_recording_date": p.get("date_is_recording_date"),
        },
    }


def hierarchy_rows(features):
    seen = {}
    for f in features:
        p = f["properties"]
        district_nr, district = split_district(p["stadtbezirk"])
        seen[p["stadtteil"]] = {
            "neighbourhood": p["stadtteil"],
            "neighbourhood_nr": p["stadtteil_nr"],
            "district": district,
            "district_nr": district_nr,
        }
    return list(seen.values())


def main(path):
    uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    user = os.getenv("NEO4J_USER", "neo4j")
    password = os.getenv("NEO4J_PASSWORD", "password123")

    print(f"Reading {path} ...")
    with open(path, encoding="utf-8") as fh:
        features = json.load(fh)["features"]
    print(f"{len(features)} features")

    driver = GraphDatabase.driver(uri, auth=(user, password))
    driver.verify_connectivity()

    with driver.session() as session:
        for stmt in SCHEMA:
            session.run(stmt).consume()
        session.run("CALL db.awaitIndexes(300)").consume()

        rows = hierarchy_rows(features)
        session.run(HIERARCHY_QUERY, city=CITY, rows=rows).consume()
        print(f"Hierarchy: {len({r['district'] for r in rows})} districts, {len(rows)} neighbourhoods")

        videos = [video_row(f) for f in features]
        session.execute_write(lambda tx: tx.run(VIDEO_QUERY, rows=videos).consume())
        count = session.run("MATCH (v:Video)-[:IN]->(:Neighbourhood) RETURN count(v) AS n").single()["n"]
        print(f"{count} videos linked to a neighbourhood")

    driver.close()
    print("Done.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python load_youtube.py <file.geojson>")
    main(sys.argv[1])
