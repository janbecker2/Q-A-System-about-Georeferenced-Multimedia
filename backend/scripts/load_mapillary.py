"""
Load Mapillary images from a GeoJSON file into Neo4j.

Graph model:
    (:Image)-[:HAS_LOCATION]->(:Location)
    (:Image)-[:IN]->(:Neighbourhood)-[:PART_OF]->(:District)-[:PART_OF]->(:City)

Mapping of GeoJSON properties:
    district / district_nr        -> Neighbourhood  (Stadtteil, e.g. "Josef")
    stadtbezirk / stadtbezirk_nr  -> District       (Stadtbezirk, e.g. "Innenstadtring")
    (fixed)                       -> City "Münster"

Usage:
    pip install neo4j
    NEO4J_URI=bolt://localhost:7687 NEO4J_USER=neo4j NEO4J_PASSWORD=password123 \
        python load_mapillary.py mapillary_muenster_signs.geojson

The script uses MERGE everywhere, so it is safe to run it more than once.
"""

import json
import os
import sys
import time

from neo4j import GraphDatabase

CITY = "Münster"
BATCH_SIZE = 5000

SCHEMA = [
    "CREATE CONSTRAINT image_id IF NOT EXISTS FOR (i:Image) REQUIRE i.id IS UNIQUE",
    "CREATE CONSTRAINT video_id IF NOT EXISTS FOR (v:Video) REQUIRE v.id IS UNIQUE",
    "CREATE CONSTRAINT neighbourhood_name IF NOT EXISTS FOR (n:Neighbourhood) REQUIRE n.name IS UNIQUE",
    "CREATE CONSTRAINT district_name IF NOT EXISTS FOR (d:District) REQUIRE d.name IS UNIQUE",
    "CREATE CONSTRAINT city_name IF NOT EXISTS FOR (c:City) REQUIRE c.name IS UNIQUE",
    "CREATE CONSTRAINT location_lonlat IF NOT EXISTS FOR (l:Location) REQUIRE (l.longitude, l.latitude) IS UNIQUE",
    "CREATE POINT INDEX location_point IF NOT EXISTS FOR (l:Location) ON (l.point)",
    "CREATE INDEX image_captured_at IF NOT EXISTS FOR (i:Image) ON (i.captured_at)",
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

IMAGE_QUERY = """
UNWIND $rows AS r
MERGE (i:Image {id: r.id})
  SET i += r.props,
      i.captured_at = datetime(r.captured_at),
      i.source = 'mapillary'
MERGE (l:Location {longitude: r.lon, latitude: r.lat})
  ON CREATE SET l.point = point({longitude: r.lon, latitude: r.lat})
MERGE (i)-[:HAS_LOCATION]->(l)
WITH i, r
MATCH (n:Neighbourhood {name: r.neighbourhood})
MERGE (i)-[:IN]->(n)
"""


def image_row(feature):
    p = feature["properties"]
    lon, lat = feature["geometry"]["coordinates"][:2]
    return {
        "id": p["id"],
        "lon": float(lon),
        "lat": float(lat),
        "captured_at": p["captured_at"],
        "neighbourhood": p["district"],
        "props": {
            "sequence_id": p.get("sequence_id"),
            "compass_angle": p.get("compass_angle"),
            "is_pano": p.get("is_pano"),
            "camera_type": p.get("camera_type"),
            "make": p.get("make"),
            "model": p.get("model"),
            "width": p.get("width"),
            "height": p.get("height"),
            "creator": p.get("creator"),
            "thumb_1024_url": p.get("thumb_1024_url"),
            # Neo4j can't store lists of maps, so only the sign values are kept here.
            "traffic_signs": p.get("traffic_sign_values") or [],
        },
    }


def hierarchy_rows(features):
    seen = {}
    for f in features:
        p = f["properties"]
        seen[p["district"]] = {
            "neighbourhood": p["district"],
            "neighbourhood_nr": p["district_nr"],
            "district": p["stadtbezirk"],
            "district_nr": p["stadtbezirk_nr"],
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
        print(f"Hierarchy: 1 city, {len({r['district'] for r in rows})} districts, {len(rows)} neighbourhoods")

        start = time.time()
        for i in range(0, len(features), BATCH_SIZE):
            batch = [image_row(f) for f in features[i : i + BATCH_SIZE]]
            session.execute_write(lambda tx, b=batch: tx.run(IMAGE_QUERY, rows=b).consume())
            done = min(i + BATCH_SIZE, len(features))
            print(f"  {done}/{len(features)} images ({time.time() - start:.0f}s)")

    driver.close()
    print("Done.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python load_mapillary.py <file.geojson>")
    main(sys.argv[1])