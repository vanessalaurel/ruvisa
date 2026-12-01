"""Shim. The database is MongoDB now. See backend/app/db/schema.py.

init_db() creates indexes. get_db() no longer returns a SQLite connection.
"""

import logging

logger = logging.getLogger(__name__)


def init_db() -> None:
    from backend.app.db.schema import ensure_indexes

    try:
        ensure_indexes()
    except Exception:
        logger.warning("MongoDB is not reachable. Start it and set MONGODB_URI. See backend/README.md.")


def get_db():
    raise RuntimeError(
        "SQLite was removed. Call the functions in db.crud; they read and write MongoDB. "
        "See backend/README.md."
    )
