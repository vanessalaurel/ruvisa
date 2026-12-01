"""Shim. The FastAPI app lives in backend/app/main.py.

`uvicorn api.main:app` and `uvicorn backend.app.main:app` start the same app.
"""

from backend.app.main import app

__all__ = ["app"]
