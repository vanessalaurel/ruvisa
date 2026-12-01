"""Settings read from the environment (and the repo .env file).

A setting is a value that changes between your laptop and a server
(database address, upload folder) and should not be hardcoded.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# backend/app/config.py -> parents[2] is the repository root
ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

# Where MongoDB is running. Local default needs no password.
# Atlas (free M0) looks like: mongodb+srv://user:pass@cluster.mongodb.net/
MONGODB_URI = os.environ.get("MONGODB_URI", "mongodb://localhost:27017")
MONGODB_DB = os.environ.get("MONGODB_DB", "ruvisa")

# Face photos stay on disk. The database only stores the file path.
UPLOAD_DIR = ROOT / "uploads"
