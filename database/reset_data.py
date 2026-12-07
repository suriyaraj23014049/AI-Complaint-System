import os
import shutil
import sqlite3
from datetime import datetime
from werkzeug.security import generate_password_hash

DB = "company.db"

# ---------- 1. Backup first, so nothing is lost by accident ----------
backup_name = f"company_backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}.db"
shutil.copy(DB, backup_name)
print(f"Backup saved as {backup_name}\n")

connection = sqlite3.connect(DB)
cursor = connection.cursor()

# ---------- 2. Delete staff (employee) data ----------
if input("Delete ALL staff/employee records? (yes/no): ").strip().lower() == "yes":
    cursor.execute("DELETE FROM staff")
    cursor.execute("DELETE FROM sqlite_sequence WHERE name='staff'")  # restart IDs at 1
    print("Staff cleared.")

# ---------- 3. Delete complaints ----------
if input("Delete ALL complaints too? (yes/no): ").strip().lower() == "yes":
    cursor.execute("DELETE FROM complaints")
    cursor.execute("DELETE FROM sqlite_sequence WHERE name='complaints'")
    print("Complaints cleared.")

    # remove uploaded evidence files as well
    upload_dir = os.path.join("static", "uploads")
    if os.path.isdir(upload_dir):
        for f in os.listdir(upload_dir):
            os.remove(os.path.join(upload_dir, f))
        print("Uploaded evidence files cleared.")

# ---------- 4. Reset administrator password ----------
if input("Reset administrator password? (yes/no): ").strip().lower() == "yes":
    new_password = input("Enter NEW admin password: ").strip()
    if new_password:
        cursor.execute(
            "UPDATE users SET password=? WHERE role='Admin'",
            (generate_password_hash(new_password),)
        )
        if cursor.rowcount == 0:
            cursor.execute(
                "INSERT INTO users(username, password, role) VALUES('administrator', ?, 'Admin')",
                (generate_password_hash(new_password),)
            )
        print("Administrator password updated.")

connection.commit()
connection.close()
print("\nDone.")