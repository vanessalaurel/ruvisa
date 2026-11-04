"""FastAPI application for the skincare advisory system."""

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

import db.crud as crud  # noqa: E402
from db.database import init_db  # noqa: E402
from .routes import router  # noqa: E402

logger = logging.getLogger(__name__)

UPLOAD_DIR = Path(__file__).resolve().parent.parent / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    np, nr = crud.count_catalog_rows()
    logger.info("Catalog (SQLite): %d products, %d review-score rows", np, nr)
    if np == 0:
        logger.warning(
            "Product catalog is empty. Populate with: python scripts/migrate_products_to_sqlite.py"
        )
    from agent.graph import get_mcp_tools

    mcp_tools = await get_mcp_tools()
    logger.info("MCP tools loaded: %d", len(mcp_tools))
    yield


app = FastAPI(
    title="Skincare Advisory Agent",
    description="AI-powered skincare analysis and product recommendation system",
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
    """Tunnel/browser often opens / only — send users to the health check."""
    return RedirectResponse(url="/health", status_code=307)


@app.get("/health")
async def health():
    np, nr = crud.count_catalog_rows()
    return {
        "status": "ok",
        "service": "skincare-agent",
        "catalog_products": np,
        "catalog_review_scores": nr,
    }
