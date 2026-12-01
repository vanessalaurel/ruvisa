"""Shim so existing code can keep `import db.crud`.

The functions are implemented in backend/app/db/repositories/.
Open backend/README.md for the map of files and the MongoDB schema.
"""

from backend.app.db.repositories import *  # noqa: F401,F403
from backend.app.db.repositories import __all__

__all__ = __all__
