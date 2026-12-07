"""Set the password of an admin-panel account (admin / manager / employee ...).

Usage (from the AI_Complaint_System folder):
    python -m database.set_password manager
"""
import sys
import getpass
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
from werkzeug.security import generate_password_hash  # noqa: E402


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(1)

    username = sys.argv[1]
    password = getpass.getpass(f"New password for '{username}': ")
    if len(password) < 8 or password != getpass.getpass("Repeat: "):
        print("Passwords must match and be at least 8 characters.")
        sys.exit(1)

    with config.db() as connection:
        cur = connection.execute(
            "UPDATE users SET password=? WHERE username=?", (generate_password_hash(password), username)
        )
        if cur.rowcount == 0:
            print(f"No admin-panel user called '{username}'.")
            sys.exit(1)

    print(f"Password for '{username}' updated.")


if __name__ == "__main__":
    main()
