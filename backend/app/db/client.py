"""One shared MongoDB connection for the whole process.

PyMongo is synchronous, matching the existing repository functions
(they are called from FastAPI routes and from the agent tools).
"""

import logging
from datetime import datetime, timezone

from pymongo import MongoClient, ReturnDocument

from backend.app.config import MONGODB_DB, MONGODB_URI

logger = logging.getLogger(__name__)

_client: MongoClient | None = None


def get_client() -> MongoClient:
    global _client
    if _client is None:
        _client = MongoClient(MONGODB_URI, serverSelectionTimeoutMS=3000)
    return _client


def get_database():
    db = get_client()[MONGODB_DB]
    # Fail fast with a clear error if nothing is listening, instead of hanging.
    db.command("ping")
    return db


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def next_id(collection_name: str) -> int:
    """Integer ids, so API responses stay the same shape SQLite used (analysis_id, etc.)."""
    from .schema import COUNTERS

    doc = get_database()[COUNTERS].find_one_and_update(
        {"_id": collection_name},
        {"$inc": {"seq": 1}},
        upsert=True,
        return_document=ReturnDocument.AFTER,
    )
    return int(doc["seq"])


def public(doc: dict | None, *drop: str) -> dict | None:
    """A document safe to return: no Mongo _id, no password hash."""
    if not doc:
        return None
    hidden = {"_id", "password_hash", *drop}
    return {k: v for k, v in doc.items() if k not in hidden}
