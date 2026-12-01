#!/usr/bin/env python3
"""Reset a user's password by email (local dev / server admin use).

Usage:
  PYTHONPATH=. python3 scripts/reset_password.py nessa04@gmail.com newpassword123
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from db.database import init_db
from db.crud import list_user_emails, set_password_by_email


def main():
    if len(sys.argv) != 3:
        print("Usage: PYTHONPATH=. python3 scripts/reset_password.py <email> <new_password>")
        sys.exit(1)

    email = sys.argv[1].strip().lower()
    new_password = sys.argv[2]
    if len(new_password) < 6:
        print("Password must be at least 6 characters.")
        sys.exit(1)

    init_db()
    row = set_password_by_email(email, new_password)
    if not row:
        print(f"No user found for email: {email}")
        print("\nRegistered emails:")
        for user in list_user_emails():
            print(f"  - {user.get('email')} ({user.get('name')})")
        sys.exit(1)
    print(f"Password updated for {row.get('name')} <{row.get('email')}>")


if __name__ == "__main__":
    main()
