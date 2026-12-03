"""MongoDB Atlas helpers: connection, metadata-indexed vector search, inserts, and session chat history."""
from datetime import datetime, timezone
import time

from pymongo import MongoClient
from pymongo.collection import Collection
from pymongo.errors import PyMongoError
from pymongo.operations import SearchIndexModel

import config

_client: MongoClient | None = None
_FILTER_FIELDS = ("source", "section", "candidate", "doc_type")


def get_client() -> MongoClient:
    global _client
    if _client is None:
        _client = MongoClient(config.MONGODB_URI)
    return _client


def get_collection() -> Collection:
    """Return the collection, creating it first if needed (required before creating a search index)."""
    db = get_client()[config.DB_NAME]
    if config.COLLECTION_NAME not in db.list_collection_names():
        db.create_collection(config.COLLECTION_NAME)
    return db[config.COLLECTION_NAME]


def ping() -> bool:
    get_client().admin.command("ping")
    return True


def get_vector_index_definition() -> dict:
    """Return Atlas Vector Search definition with 384-dim cosine vector and metadata filter fields."""
    return {
        "fields": [
            {
                "type": "vector",
                "path": "embedding",
                "numDimensions": config.EMBEDDING_DIM,
                "similarity": "cosine",
            },
            *[{"type": "filter", "path": field} for field in _FILTER_FIELDS],
        ]
    }


def _index_has_filter_fields(index_doc: dict) -> bool:
    definition = index_doc.get("latestDefinition") or index_doc.get("definition") or {}
    fields = definition.get("fields") or []
    existing_filters = {
        f.get("path")
        for f in fields
        if f.get("type") == "filter"
    }
    return set(_FILTER_FIELDS).issubset(existing_filters)


def is_vector_index_ready(collection: Collection) -> bool:
    """Return True if the configured Atlas Vector Search index exists and is queryable."""
    try:
        for idx in collection.list_search_indexes(config.VECTOR_INDEX_NAME):
            if idx.get("queryable"):
                return True
    except PyMongoError:
        return False
    return False


def ensure_vector_index(collection: Collection, wait: bool = True, timeout: int = 120) -> None:
    """Create or update the Atlas Vector Search index with metadata filter fields."""
    definition = get_vector_index_definition()
    existing = list(collection.list_search_indexes(config.VECTOR_INDEX_NAME))

    if not existing:
        model = SearchIndexModel(
            name=config.VECTOR_INDEX_NAME,
            type="vectorSearch",
            definition=definition,
        )
        collection.create_search_index(model=model)
    elif not _index_has_filter_fields(existing[0]):
        try:
            collection.update_search_index(config.VECTOR_INDEX_NAME, definition)
        except PyMongoError:
            pass

    if not wait:
        return

    # Index builds are asynchronous; poll until it is queryable.
    start = time.time()
    while time.time() - start < timeout:
        for idx in collection.list_search_indexes(config.VECTOR_INDEX_NAME):
            if idx.get("queryable"):
                return
        time.sleep(3)
    raise TimeoutError("Vector index was not queryable in time. Check Atlas UI.")


def replace_source_documents(collection: Collection, source: str, docs: list[dict]) -> int:
    """Delete previous chunks for `source` and insert the new ones (makes ingestion idempotent)."""
    collection.delete_many({"source": source})
    if docs:
        collection.insert_many(docs)
    return len(docs)


def vector_search(
    collection: Collection,
    query_vector: list[float],
    top_k: int = config.TOP_K,
    metadata_filter: dict | None = None,
) -> list[dict]:
    """Run an Atlas $vectorSearch (with optional metadata pre-filter) and return closest chunks."""
    vector_stage: dict = {
        "index": config.VECTOR_INDEX_NAME,
        "path": "embedding",
        "queryVector": query_vector,
        "numCandidates": max(top_k * 20, 100),
        "limit": top_k,
    }
    if metadata_filter:
        vector_stage["filter"] = metadata_filter

    pipeline = [
        {"$vectorSearch": vector_stage},
        {
            "$project": {
                "_id": 0,
                "text": 1,
                "source": 1,
                "chunk_index": 1,
                "section": 1,
                "candidate": 1,
                "doc_type": 1,
                "metadata": 1,
                "score": {"$meta": "vectorSearchScore"},
            }
        },
    ]
    return list(collection.aggregate(pipeline))


def fetch_all_chunks(
    collection: Collection,
    limit: int = 200,
    metadata_filter: dict | None = None,
) -> list[dict]:
    """Fetch stored chunks (without embeddings) for hybrid scoring or metadata-filtered fallback."""
    return list(
        collection.find(
            metadata_filter or {},
            {
                "_id": 0,
                "text": 1,
                "source": 1,
                "chunk_index": 1,
                "section": 1,
                "candidate": 1,
                "doc_type": 1,
                "metadata": 1,
            },
        )
        .sort([("source", 1), ("chunk_index", 1)])
        .limit(limit)
    )


def list_sources(collection: Collection) -> list[dict]:
    """Return ingested source filenames with chunk counts and metadata summary."""
    pipeline = [
        {
            "$group": {
                "_id": "$source",
                "chunks": {"$sum": 1},
                "sections": {"$addToSet": "$section"},
                "candidate": {"$first": "$candidate"},
                "doc_type": {"$first": "$doc_type"},
            }
        },
        {
            "$project": {
                "_id": 0,
                "source": "$_id",
                "chunks": 1,
                "sections": 1,
                "candidate": 1,
                "doc_type": 1,
            }
        },
        {"$sort": {"source": 1}},
    ]
    return list(collection.aggregate(pipeline))


def list_sections(collection: Collection, source: str | None = None) -> list[str]:
    """Return sorted distinct chunk section names, optionally filtered by source."""
    query = {"source": source} if source else {}
    sections = [s for s in collection.distinct("section", query) if s]
    return sorted(sections)


def count_documents(collection: Collection) -> int:
    return collection.count_documents({})


def clear_collection(collection: Collection) -> None:
    collection.delete_many({})


def get_chat_collection() -> Collection:
    return get_client()[config.DB_NAME][config.CHAT_COLLECTION_NAME]


def save_chat_message(
    collection: Collection,
    role: str,
    content: str,
    sources: list[dict] | None = None,
    session_id: str | None = None,
) -> None:
    doc: dict = {
        "role": role,
        "content": content,
        "sources": sources or [],
        "created_at": datetime.now(timezone.utc),
    }
    if session_id is not None:
        doc["session_id"] = session_id
    collection.insert_one(doc)


def load_chat_messages(
    collection: Collection,
    limit: int = 100,
    session_id: str | None = None,
) -> list[dict]:
    query = {"session_id": session_id} if session_id is not None else {}
    return list(
        collection.find(query, {"_id": 0, "role": 1, "content": 1, "sources": 1})
        .sort("_id", 1)
        .limit(limit)
    )


def clear_chat_history(collection: Collection, session_id: str | None = None) -> None:
    query = {"session_id": session_id} if session_id is not None else {}
    collection.delete_many(query)
