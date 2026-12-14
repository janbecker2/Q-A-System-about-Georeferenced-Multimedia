"""
Compute CLIP image embeddings for the Mapillary images, from Neo4j or straight from the GeoJSON.

Each image's thumbnail is downloaded, embedded with CLIP ViT-B/32 (the model from the course's
VisualQA notebook) and stored as 512 floats, normalised, so the dot product with a normalised
text embedding is the cosine similarity.

Sources and targets:
    Neo4j (default): images are read from Neo4j and the embedding is stored on the node as
        `Image.embedding`. Images whose download fails get `embedding_failed = true` and are
        skipped on later runs (MATCH (i:Image) REMOVE i.embedding_failed  to retry them).
    GeoJSON (--geojson FILE --output FILE.npz): images are read from the Mapillary GeoJSON and
        the embeddings are written to an .npz file with
            ids          image ids (str)
            embeddings   float32 array, shape (n, 512)
            failed       ids whose image could not be downloaded
        The file is saved every few batches and on exit. Ids already in it are skipped
        (--retry-failed tries the failed ones again).

Image URLs:
    With MAPILLARY_TOKEN set, a fresh 256 px thumbnail URL is requested from the Mapillary API
    (CLIP resizes to 224 px anyway). Without it, the URL still stored in Neo4j (thumb_1024_url,
    expires 21 Dec 2026) is used. The GeoJSON stores no URLs, so GeoJSON mode needs the token
    (unless a feature has a local `image_path`).

Both runs are resumable: only images without an embedding are processed.

Usage:
    pip install neo4j requests pillow numpy open_clip_torch
    pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU-only torch
    NEO4J_URI=bolt://localhost:7687 NEO4J_USER=neo4j NEO4J_PASSWORD=password123 \
        python embed_images.py --district Innenstadtring --limit 500   # try a subset first
    python embed_images.py                                             # all images
    python embed_images.py --limit 8 --dry-run                         # compute, write nothing
    MAPILLARY_TOKEN=MLY|... python embed_images.py \
        --geojson ../../data/mapillary_muenster.geojson --output clip_embeddings.npz
"""

import argparse
import io
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import open_clip
import requests
import torch
from PIL import Image

MODEL, PRETRAINED, DIMENSIONS = "ViT-B-32", "openai", 512
BATCH_SIZE = 64
DOWNLOAD_THREADS = 16
SAVE_EVERY = 20  # batches, GeoJSON mode

TODO_QUERY = """
MATCH (i:Image)-[:IN]->(:Neighbourhood)-[:PART_OF]->(d:District)
WHERE i.embedding IS NULL AND i.embedding_failed IS NULL
  AND ($district IS NULL OR toLower(d.name) = toLower($district))
RETURN i.id AS id, i.thumb_1024_url AS url
"""

# setNodeVectorProperty stores the list as 32-bit floats (half the size of a plain SET).
WRITE_QUERY = """
UNWIND $rows AS r
MATCH (i:Image {id: r.id})
CALL db.create.setNodeVectorProperty(i, 'embedding', r.embedding)
"""

FAILED_QUERY = "UNWIND $ids AS id MATCH (i:Image {id: id}) SET i.embedding_failed = true"

INDEX_QUERY = f"""
CREATE VECTOR INDEX image_embedding IF NOT EXISTS FOR (i:Image) ON i.embedding
OPTIONS {{indexConfig: {{`vector.dimensions`: {DIMENSIONS}, `vector.similarity_function`: 'cosine'}}}}
"""

TOKEN = os.getenv("MAPILLARY_TOKEN")


def thumbnail_url(row: dict):
    if TOKEN:
        r = requests.get(f"https://graph.mapillary.com/{row['id']}", params={"fields": "thumb_256_url"},
                         headers={"Authorization": f"OAuth {TOKEN}"}, timeout=10)
        r.raise_for_status()
        return r.json().get("thumb_256_url")
    return row.get("url")


def image_bytes(row: dict) -> bytes:
    path = row.get("image_path")
    if path and path != "None" and os.path.exists(path):
        with open(path, "rb") as fh:
            return fh.read()
    url = thumbnail_url(row)
    if not url:
        raise ValueError("no thumbnail URL")
    r = requests.get(url, timeout=15)
    r.raise_for_status()
    return r.content


def load(row: dict, preprocess):
    """(id, preprocessed image tensor) or (id, None) if the image cannot be downloaded."""
    try:
        return row["id"], preprocess(Image.open(io.BytesIO(image_bytes(row))).convert("RGB"))
    except Exception as e:
        print(f"  skip {row['id']}: {e}")
        return row["id"], None


def embed_all(todo: list, on_batch, dry_run: bool):
    """Embed the images in batches; on_batch(rows, failed_ids) stores each batch."""
    model, _, preprocess = open_clip.create_model_and_transforms(MODEL, pretrained=PRETRAINED)
    model.eval()

    done, failed, start = 0, 0, time.time()
    with ThreadPoolExecutor(DOWNLOAD_THREADS) as pool:
        for i in range(0, len(todo), BATCH_SIZE):
            loaded = list(pool.map(lambda row: load(row, preprocess), todo[i:i + BATCH_SIZE]))
            ok = [(image_id, t) for image_id, t in loaded if t is not None]
            bad = [image_id for image_id, t in loaded if t is None]

            rows = []
            if ok:
                with torch.no_grad():
                    emb = model.encode_image(torch.stack([t for _, t in ok]))
                    emb = emb / emb.norm(dim=-1, keepdim=True)
                rows = [{"id": image_id, "embedding": e.tolist()} for (image_id, _), e in zip(ok, emb)]

            if not dry_run:
                on_batch(rows, bad)

            done, failed = done + len(rows), failed + len(bad)
            rate = done / max(time.time() - start, 1e-9)
            print(f"  {done + failed}/{len(todo)} ({failed} failed, {rate:.1f} images/s)")
            if dry_run and rows:
                print(f"  first embedding: {len(rows[0]['embedding'])} values, "
                      f"norm {sum(v * v for v in rows[0]['embedding']) ** 0.5:.3f}")


def run_neo4j(args):
    from neo4j import GraphDatabase

    if not TOKEN:
        print("MAPILLARY_TOKEN not set: using the thumbnail URLs stored in Neo4j (they expire).")

    driver = GraphDatabase.driver(os.getenv("NEO4J_URI", "bolt://localhost:7687"),
                                  auth=(os.getenv("NEO4J_USER", "neo4j"),
                                        os.getenv("NEO4J_PASSWORD", "password123")))
    driver.verify_connectivity()

    with driver.session() as session:
        todo = session.run(TODO_QUERY, district=args.district).data()[:args.limit]
        print(f"{len(todo)} images to embed{' (dry run)' if args.dry_run else ''}")
        if not args.dry_run:
            session.run(INDEX_QUERY).consume()

        def store(rows, bad):
            if rows:
                session.run(WRITE_QUERY, rows=rows).consume()
            if bad:
                session.run(FAILED_QUERY, ids=bad).consume()

        embed_all(todo, store, args.dry_run)

    driver.close()


def save_npz(path, ids, embeddings, failed):
    tmp = path[:-4] + ".tmp.npz"
    np.savez(tmp, ids=np.array(ids, dtype=str),
             embeddings=np.array(embeddings, dtype=np.float32).reshape(-1, DIMENSIONS),
             failed=np.array(failed, dtype=str))
    os.replace(tmp, path)


def run_geojson(args):
    print(f"Reading {args.geojson} ...")
    with open(args.geojson, encoding="utf-8") as fh:
        features = json.load(fh)["features"]

    ids, embeddings, failed = [], [], []
    if os.path.exists(args.output):
        data = np.load(args.output)
        ids, embeddings, failed = list(data["ids"]), list(data["embeddings"]), list(data["failed"])
    if args.retry_failed:
        failed = []

    skip = set(ids) | set(failed)
    todo = [f["properties"] for f in features
            if f["properties"]["id"] not in skip
            and (args.district is None or str(f["properties"].get("stadtbezirk", "")).lower() == args.district.lower())
            ][:args.limit]
    print(f"{len(ids)} already embedded, {len(todo)} images to embed{' (dry run)' if args.dry_run else ''}")
    if todo and not TOKEN:
        print("MAPILLARY_TOKEN not set: the GeoJSON has no image URLs, only local image_path files can be used.")

    batches = 0

    def store(rows, bad):
        nonlocal batches
        ids.extend(r["id"] for r in rows)
        embeddings.extend(r["embedding"] for r in rows)
        failed.extend(bad)
        batches += 1
        if batches % SAVE_EVERY == 0:
            save_npz(args.output, ids, embeddings, failed)

    try:
        embed_all(todo, store, args.dry_run)
    finally:
        if not args.dry_run:
            save_npz(args.output, ids, embeddings, failed)
            print(f"Saved {len(ids)} embeddings ({len(failed)} failed) -> {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--district", help="only images in this Stadtbezirk, e.g. Innenstadtring")
    parser.add_argument("--limit", type=int, help="process at most this many images")
    parser.add_argument("--dry-run", action="store_true", help="compute embeddings but write nothing")
    parser.add_argument("--geojson", metavar="FILE", help="read images from this GeoJSON instead of Neo4j")
    parser.add_argument("--output", metavar="FILE.npz", help="embeddings file for --geojson")
    parser.add_argument("--retry-failed", action="store_true", help="with --geojson: retry images that failed before")
    args = parser.parse_args()

    if args.geojson:
        if not args.output or not args.output.endswith(".npz"):
            parser.error("--geojson needs --output FILE.npz")
        run_geojson(args)
    else:
        if args.output or args.retry_failed:
            parser.error("--output and --retry-failed only apply with --geojson")
        run_neo4j(args)
    print("Done.")


if __name__ == "__main__":
    main()
