"""FastAPI application.

Request path: browser -> this file mounts /api -> backend/app/api/routes.py
-> backend/app/db/repositories -> MongoDB.

Run from the repo root:
    uvicorn backend.app.main:app --host 0.0.0.0 --port 8001
The old command `uvicorn api.main:app` still works; api/main.py forwards here.
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from backend.app.api.routes import router
from backend.app.config import UPLOAD_DIR
from backend.app.db.repositories import count_catalog_rows
from backend.app.db.schema import ensure_indexes

logger = logging.getLogger(__name__)
UPLOAD_DIR.mkdir(exist_ok=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        ensure_indexes()
        n_products, n_scores = count_catalog_rows()
        logger.info("Catalog (MongoDB): %d products, %d review-score rows", n_products, n_scores)
        if n_products == 0:
            logger.warning(
                "Product catalog is empty. Populate with: python scripts/migrate_sqlite_to_mongo.py"
            )
    except Exception:
        logger.exception("MongoDB is not reachable. Set MONGODB_URI and start MongoDB.")
    from agent.graph import get_mcp_tools

    mcp_tools = await get_mcp_tools()
    logger.info("MCP tools loaded: %d", len(mcp_tools))
    yield


app = FastAPI(
    title="Ruvisa",
    description="AI skincare analysis and product recommendation",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router, prefix="/api")
app.mount("/api/uploads", StaticFiles(directory=str(UPLOAD_DIR)), name="uploads")


@app.get("/")
async def root():
    return RedirectResponse(url="/health", status_code=307)


@app.get("/health")
async def health():
    try:
        n_products, n_scores = count_catalog_rows()
        db_status = "ok"
    except Exception as exc:
        n_products, n_scores, db_status = 0, 0, f"unreachable: {exc}"
    return {
        "status": "ok" if db_status == "ok" else "degraded",
        "service": "skincare-agent",
        "database": db_status,
        "catalog_products": n_products,
        "catalog_review_scores": n_scores,
    }
