"""MongoDB Atlas helpers: connection, vector index, inserts, and vector search."""
import time

from pymongo import MongoClient
from pymongo.collection import Collection
from pymongo.operations import SearchIndexModel

import config

_client: MongoClient | None = None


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


def ensure_vector_index(collection: Collection, wait: bool = True, timeout: int = 120) -> None:
    """Create the Atlas Vector Search index if it doesn't exist yet."""
    existing = {idx["name"] for idx in collection.list_search_indexes()}
    if config.VECTOR_INDEX_NAME not in existing:
        model = SearchIndexModel(
            name=config.VECTOR_INDEX_NAME,
            type="vectorSearch",
            definition={
                "fields": [
                    {
                        "type": "vector",
                        "path": "embedding",
                        "numDimensions": config.EMBEDDING_DIM,
                        "similarity": "cosine",
                    }
                ]
            },
        )
        collection.create_search_index(model=model)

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


def vector_search(collection: Collection, query_vector: list[float], top_k: int = config.TOP_K) -> list[dict]:
    """Run an Atlas $vectorSearch and return the closest chunks with their scores."""
    pipeline = [
        {
            "$vectorSearch": {
                "index": config.VECTOR_INDEX_NAME,
                "path": "embedding",
                "queryVector": query_vector,
                "numCandidates": max(top_k * 20, 100),
                "limit": top_k,
            }
        },
        {
            "$project": {
                "_id": 0,
                "text": 1,
                "source": 1,
                "chunk_index": 1,
                "score": {"$meta": "vectorSearchScore"},
            }
        },
    ]
    return list(collection.aggregate(pipeline))


def count_documents(collection: Collection) -> int:
    return collection.count_documents({})


def clear_collection(collection: Collection) -> None:
    collection.delete_many({})


def get_chat_collection() -> Collection:
    return get_client()[config.DB_NAME]["chat_history"]


def save_chat_message(collection: Collection, role: str, content: str, sources: list[dict] | None = None) -> None:
    collection.insert_one({
        "role": role,
        "content": content,
        "sources": sources or [],
    })


def load_chat_messages(collection: Collection, limit: int = 100) -> list[dict]:
    messages = list(collection.find({}, {"_id": 0, "role": 1, "content": 1, "sources": 1}).sort("_id", 1).limit(limit))
    return messages


def clear_chat_history(collection: Collection) -> None:
    collection.delete_many({})
