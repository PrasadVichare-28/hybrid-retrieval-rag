"""
Knowledge Base Ingestion Script
================================
Run this ONCE after:
  - Initial setup (to embed the KB for the first time)
  - Adding new rows to knowledge_base.csv via generate_kb.py
  - Changing the embedding model in .env

This script:
  1. Reads knowledge_base.csv
  2. Embeds every row using OpenAI text-embedding-3-small
  3. Upserts all vectors into a Qdrant collection (creates it if absent)

After this runs, the app (app.py) and API (api.py) connect to Qdrant at
startup with zero embedding — cold start takes ~0.2s instead of ~5s.

Usage:
    python ingest.py                    # embed full KB
    python ingest.py --recreate         # drop + recreate collection first
    python ingest.py --batch-size 50    # control API batch size

Why upsert instead of insert?
  Upsert is idempotent — re-running the script won't duplicate vectors.
  Each point ID is the KB row's issue_id, so re-ingesting the same row
  overwrites the old vector rather than creating a duplicate.
"""

import argparse
import sys
import time

import numpy as np
import pandas as pd
from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    PointStruct,
    VectorParams,
)
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn
from sklearn.preprocessing import normalize

from src.config import settings

console = Console()


def get_qdrant_client() -> QdrantClient:
    return QdrantClient(host=settings.QDRANT_HOST, port=settings.QDRANT_PORT)


def ensure_collection(client: QdrantClient, recreate: bool = False) -> None:
    """
    Create the Qdrant collection if it doesn't exist.
    If recreate=True, drop and recreate (useful after changing embedding model).

    Distance.COSINE: Qdrant normalises vectors internally and uses dot product
    — equivalent to cosine similarity. Correct choice for OpenAI embeddings.
    """
    exists = client.collection_exists(settings.QDRANT_COLLECTION)

    if exists and recreate:
        console.print(
            f"[yellow]Dropping existing collection '{settings.QDRANT_COLLECTION}'...[/yellow]"
        )
        client.delete_collection(settings.QDRANT_COLLECTION)
        exists = False

    if not exists:
        console.print(
            f"[blue]Creating collection '{settings.QDRANT_COLLECTION}' "
            f"(dim={settings.EMBEDDING_DIM}, distance=COSINE)...[/blue]"
        )
        client.create_collection(
            collection_name=settings.QDRANT_COLLECTION,
            vectors_config=VectorParams(
                size=settings.EMBEDDING_DIM,
                distance=Distance.COSINE,
            ),
        )
    else:
        console.print(
            f"[green]Collection '{settings.QDRANT_COLLECTION}' already exists — "
            f"upserting (idempotent).[/green]"
        )


def embed_batch(client: OpenAI, texts: list[str]) -> np.ndarray:
    """
    Embed a batch of texts and return L2-normalised float32 vectors.

    Why L2-normalise before storing?
    Qdrant with Distance.COSINE normalises internally, so this is redundant
    for Qdrant — but it's good practice and makes vectors portable to other
    stores (e.g. FAISS IndexFlatIP) without re-normalisation.
    """
    response = client.embeddings.create(
        model=settings.EMBEDDING_MODEL,
        input=texts,
    )
    vectors = np.array(
        [item.embedding for item in response.data], dtype=np.float32
    )
    return normalize(vectors, norm="l2")


def build_search_text(row: pd.Series) -> str:
    """Same concatenation logic as HybridRetriever._build_search_text()."""
    return (
        str(row.get("category", ""))
        + " "
        + str(row.get("subcategory", ""))
        + " "
        + str(row.get("issue_description", ""))
    ).strip()


def ingest(kb_path: str, batch_size: int = 50, recreate: bool = False) -> None:
    """
    Main ingestion pipeline.

    Each Qdrant point stores:
      - id: the KB row's issue_id (int) — enables idempotent upserts
      - vector: L2-normalised embedding of (category + subcategory + description)
      - payload: all KB columns + row_index (used by retrieval.py to align
        Qdrant results back to DataFrame positions)
    """
    settings.validate()

    console.print("\n[bold]Hybrid RAG — Knowledge Base Ingestion[/bold]")
    console.print(f"  KB path       : {kb_path}")
    console.print(f"  Qdrant        : {settings.QDRANT_HOST}:{settings.QDRANT_PORT}")
    console.print(f"  Collection    : {settings.QDRANT_COLLECTION}")
    console.print(f"  Embedding model: {settings.EMBEDDING_MODEL}")
    console.print(f"  Batch size    : {batch_size}\n")

    # Load KB
    try:
        df = pd.read_csv(kb_path)
    except FileNotFoundError:
        console.print(f"[red]KB file not found: {kb_path}[/red]")
        console.print(
            "[yellow]Run generate_kb.py first to create the knowledge base.[/yellow]"
        )
        sys.exit(1)

    console.print(f"Loaded {len(df)} rows from KB.")

    # Validate required columns
    required_cols = {"issue_id", "category", "subcategory", "journey_stage",
                     "issue_description", "resolution_steps"}
    missing = required_cols - set(df.columns)
    if missing:
        console.print(f"[red]KB is missing columns: {missing}[/red]")
        sys.exit(1)

    # Connect to Qdrant
    qdrant = get_qdrant_client()
    try:
        qdrant.get_collections()
    except Exception as exc:
        console.print(f"[red]Cannot connect to Qdrant at "
                      f"{settings.QDRANT_HOST}:{settings.QDRANT_PORT}[/red]")
        console.print("[yellow]Make sure Docker is running: "
                      "docker-compose up -d[/yellow]")
        console.print(f"Error: {exc}")
        sys.exit(1)

    ensure_collection(qdrant, recreate=recreate)

    openai_client = OpenAI(api_key=settings.OPENAI_API_KEY)

    # Process in batches
    total = len(df)
    points_upserted = 0
    start = time.time()

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total} rows"),
        console=console,
    ) as progress:
        task = progress.add_task("Embedding and upserting...", total=total)

        for batch_start in range(0, total, batch_size):
            batch = df.iloc[batch_start : batch_start + batch_size]
            texts = [build_search_text(row) for _, row in batch.iterrows()]

            # Embed this batch
            vectors = embed_batch(openai_client, texts)

            # Build Qdrant points
            points = []
            for i, (df_idx, row) in enumerate(batch.iterrows()):
                payload = {
                    "row_index": int(df_idx),   # position in DataFrame for score alignment
                    "issue_id": str(row.get("issue_id", df_idx)),
                    "category": str(row.get("category", "")),
                    "subcategory": str(row.get("subcategory", "")),
                    "journey_stage": str(row.get("journey_stage", "")),
                    "issue_description": str(row.get("issue_description", "")),
                    "resolution_steps": str(row.get("resolution_steps", "")),
                }
                points.append(
                    PointStruct(
                        id=int(row.get("issue_id", df_idx)),
                        vector=vectors[i].tolist(),
                        payload=payload,
                    )
                )

            qdrant.upsert(
                collection_name=settings.QDRANT_COLLECTION,
                points=points,
            )
            points_upserted += len(points)
            progress.update(task, advance=len(batch))

    elapsed = time.time() - start
    collection_info = qdrant.get_collection(settings.QDRANT_COLLECTION)

    console.print(f"\n[bold green]Ingestion complete.[/bold green]")
    console.print(f"  Rows processed  : {total}")
    console.print(f"  Points upserted : {points_upserted}")
    console.print(f"  Vectors in store: {collection_info.points_count}")
    console.print(f"  Time taken      : {elapsed:.1f}s")
    console.print(
        f"\n[bold]You can now start the app:[/bold]\n"
        f"  streamlit run app.py\n"
        f"  uvicorn api:app --reload\n"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Embed the knowledge base and upsert into Qdrant.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--kb-path",
        default=settings.KB_PATH,
        help=f"Path to knowledge_base.csv (default: {settings.KB_PATH})",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=50,
        help="Number of rows per OpenAI embedding API call (default: 50).",
    )
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Drop and recreate the Qdrant collection before ingesting. "
             "Use this after changing the embedding model.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    ingest(
        kb_path=args.kb_path,
        batch_size=args.batch_size,
        recreate=args.recreate,
    )
