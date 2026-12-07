import sqlite3
from werkzeug.security import generate_password_hash

connection = sqlite3.connect("company.db")

cursor = connection.cursor()

# ---------------- USERS ----------------

cursor.execute("""
CREATE TABLE IF NOT EXISTS users(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT UNIQUE,
    password TEXT,
    role TEXT
)
""")

# ---------------- STAFF ----------------

cursor.execute("""
CREATE TABLE IF NOT EXISTS staff(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT,
    department TEXT,
    username TEXT UNIQUE,
    password TEXT
)
""")

# ---------------- COMPLAINTS ----------------

cursor.execute("""
CREATE TABLE IF NOT EXISTS complaints(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT,
    department TEXT,
    complaint TEXT,
    category TEXT,
    priority TEXT,
    estimated_time TEXT,
    status TEXT,
    assigned_to TEXT,
    created_at TEXT,
    due_date TEXT,
    is_anonymous INTEGER DEFAULT 0,
    attachment TEXT,
    feedback_rating INTEGER,
    feedback_comment TEXT
)
""")

# ---------------- DEFAULT USERS (passwords hashed) ----------------

users = [
    ("admin", "admin123", "Admin"),
    ("manager", "manager123", "Manager"),
    ("employee", "employee123", "Employee")
]

for username, password, role in users:
    cursor.execute("""
    INSERT OR IGNORE INTO users(username,password,role)
    VALUES(?,?,?)
    """, (username, generate_password_hash(password), role))

connection.commit()

print("Database Created Successfully")

connection.close()