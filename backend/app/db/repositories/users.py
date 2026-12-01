"""User accounts: register, login, profile, settings.

Replaces the users section of the old db/crud.py. Passwords are hashed here
and never included in the dicts these functions return.
"""

import hashlib
import secrets

from backend.app.db.client import get_database, now_iso, public
from backend.app.db.schema import USERS


def _hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    digest = hashlib.sha256((salt + password).encode()).hexdigest()
    return f"{salt}:{digest}"


def _verify_password(password: str, stored: str) -> bool:
    if not stored or ":" not in stored:
        return False
    salt, digest = stored.split(":", 1)
    return hashlib.sha256((salt + password).encode()).hexdigest() == digest


def _users():
    return get_database()[USERS]


def register_user(
    email: str, password: str, name: str,
    skin_type: str | None = None, concerns: list[str] | None = None,
) -> dict | None:
    """Return the new user, or None if that email is already registered."""
    email = email.lower()
    if _users().find_one({"email": email}):
        return None
    doc = {
        "user_id": secrets.token_hex(8),
        "name": name,
        "email": email,
        "password_hash": _hash_password(password),
        "skin_type": skin_type,
        "concerns": concerns or [],
        "created_at": now_iso(),
    }
    _users().insert_one(doc)
    return public(doc)


def login_user(email: str, password: str) -> dict | None:
    row = _users().find_one({"email": email.lower()})
    if not row or not _verify_password(password, row.get("password_hash", "")):
        return None
    return public(row)


def create_user(user_id: str, name: str | None = None, skin_type: str | None = None) -> dict:
    """Insert the user if missing (chat and scans call this with a client-side id)."""
    _users().update_one(
        {"user_id": user_id},
        {"$setOnInsert": {"user_id": user_id, "name": name, "concerns": [], "created_at": now_iso()}},
        upsert=True,
    )
    if skin_type:
        _users().update_one({"user_id": user_id}, {"$set": {"skin_type": skin_type}})
    return public(_users().find_one({"user_id": user_id})) or {}


def update_user_profile(user_id: str, skin_type: str | None = None,
                        concerns: list[str] | None = None) -> dict | None:
    updates = {}
    if skin_type:
        updates["skin_type"] = skin_type
    if concerns is not None:
        updates["concerns"] = concerns
    if updates:
        _users().update_one({"user_id": user_id}, {"$set": updates})
    return public(_users().find_one({"user_id": user_id}))


def update_user_settings(user_id: str, name: str | None = None,
                         email: str | None = None,
                         current_password: str | None = None,
                         new_password: str | None = None) -> dict | str:
    """Return the updated user, or an error string the route turns into HTTP 400."""
    row = _users().find_one({"user_id": user_id})
    if not row:
        return "User not found"
    updates = {}
    if new_password:
        if not current_password or not _verify_password(current_password, row.get("password_hash", "")):
            return "Current password is incorrect"
        updates["password_hash"] = _hash_password(new_password)
    if name and name.strip():
        updates["name"] = name.strip()
    if email and email.strip():
        taken = _users().find_one({"email": email.lower().strip(), "user_id": {"$ne": user_id}})
        if taken:
            return "Email already in use"
        updates["email"] = email.lower().strip()
    if updates:
        _users().update_one({"user_id": user_id}, {"$set": updates})
    return public(_users().find_one({"user_id": user_id})) or "User not found"


def get_user(user_id: str) -> dict | None:
    return public(_users().find_one({"user_id": user_id}))


def set_password_by_email(email: str, new_password: str) -> dict | None:
    """Used by scripts/reset_password.py."""
    row = _users().find_one({"email": email.lower()})
    if not row:
        return None
    _users().update_one({"user_id": row["user_id"]}, {"$set": {"password_hash": _hash_password(new_password)}})
    return public(row)


def list_user_emails() -> list[dict]:
    return [
        {"email": d.get("email"), "name": d.get("name")}
        for d in _users().find({}, {"email": 1, "name": 1}).sort("created_at", -1)
    ]
