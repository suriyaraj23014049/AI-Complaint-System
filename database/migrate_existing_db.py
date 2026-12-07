import sqlite3
from werkzeug.security import generate_password_hash

connection = sqlite3.connect("company.db")
cursor = connection.cursor()

# ---------------- ADD NEW COLUMNS TO COMPLAINTS ----------------

new_columns = [
    ("created_at", "TEXT"),
    ("due_date", "TEXT"),
    ("is_anonymous", "INTEGER DEFAULT 0"),
    ("attachment", "TEXT"),
    ("feedback_rating", "INTEGER"),
    ("feedback_comment", "TEXT"),
]

for col_name, col_type in new_columns:
    try:
        cursor.execute(f"ALTER TABLE complaints ADD COLUMN {col_name} {col_type}")
        print(f"Added column: {col_name}")
    except sqlite3.OperationalError:
        print(f"Column already exists, skipping: {col_name}")


# ---------------- HASH EXISTING PLAINTEXT PASSWORDS ----------------

def hash_existing_passwords(table):
    cursor.execute(f"SELECT id, password FROM {table}")
    rows = cursor.fetchall()
    for row_id, pwd in rows:
        if pwd and not pwd.startswith("pbkdf2:"):
            hashed = generate_password_hash(pwd)
            cursor.execute(f"UPDATE {table} SET password=? WHERE id=?", (hashed, row_id))
            print(f"Hashed password in '{table}' for id={row_id}")

hash_existing_passwords("users")
hash_existing_passwords("staff")

connection.commit()
connection.close()

print("\nMigration complete! Your existing data is safe.")
print("Old login credentials still work (admin/admin123 etc.) — just now stored securely.")