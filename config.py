"""
Central paths + database helpers.

Every file the app reads or writes is resolved from here, so the app works no
matter which folder it is started from (needed for gunicorn / Docker).

DATA_DIR (env var) decides where *mutable* data lives:
  - not set  -> the project folder itself (same as before: company.db, ai/, static/uploads)
  - set      -> e.g. /data on a server with a persistent disk. On first start the
                current database, training data and models are copied there.
"""
import os
import shutil
import sqlite3
import secrets
from contextlib import contextmanager

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.abspath(os.environ.get("DATA_DIR", BASE_DIR))

DB_PATH = os.path.join(DATA_DIR, "company.db")
AI_DIR = os.path.join(DATA_DIR, "ai")
DATASET_PATH = os.path.join(AI_DIR, "dataset.csv")
CATEGORY_MODEL_PATH = os.path.join(AI_DIR, "category_model.pkl")
PRIORITY_MODEL_PATH = os.path.join(AI_DIR, "priority_model.pkl")
TIME_MODEL_PATH = os.path.join(AI_DIR, "time_model.pkl")
STATS_PATH = os.path.join(AI_DIR, "model_stats.json")
HISTORY_PATH = os.path.join(AI_DIR, "model_history.json")
UPLOAD_FOLDER = os.path.join(DATA_DIR, "static", "uploads")
NOTIFY_LOG_PATH = os.path.join(DATA_DIR, "notifications.log")
SECRET_KEY_PATH = os.path.join(DATA_DIR, ".secret_key")

_SEED_FILES = [
    "company.db",
    "ai/dataset.csv",
    "ai/category_model.pkl",
    "ai/priority_model.pkl",
    "ai/time_model.pkl",
    "ai/model_stats.json",
    "ai/model_history.json",
]


def seed_data_dir():
    """Copy the bundled data into DATA_DIR the first time (never overwrites)."""
    os.makedirs(AI_DIR, exist_ok=True)
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
    if DATA_DIR == BASE_DIR:
        return
    for rel in _SEED_FILES:
        src = os.path.join(BASE_DIR, rel)
        dst = os.path.join(DATA_DIR, rel)
        if os.path.exists(src) and not os.path.exists(dst):
            shutil.copy2(src, dst)


def get_secret_key():
    """SECRET_KEY env var, else a random key generated once and stored in DATA_DIR."""
    key = os.environ.get("SECRET_KEY")
    if key:
        return key
    if os.path.exists(SECRET_KEY_PATH):
        with open(SECRET_KEY_PATH, "r", encoding="utf-8") as f:
            key = f.read().strip()
        if key:
            return key
    key = secrets.token_hex(32)
    with open(SECRET_KEY_PATH, "w", encoding="utf-8") as f:
        f.write(key)
    return key


def connect():
    return sqlite3.connect(DB_PATH, timeout=15)


@contextmanager
def db():
    """Open a connection that is ALWAYS closed (commit on success, rollback on error).
    Fixes the 'database is locked' errors caused by connections left open after an exception."""
    connection = connect()
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def init_db():
    """Create missing tables/columns. Purely additive: existing data is never touched."""
    with db() as connection:
        cur = connection.cursor()
        cur.execute("""
        CREATE TABLE IF NOT EXISTS users(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE, password TEXT, role TEXT)""")
        cur.execute("""
        CREATE TABLE IF NOT EXISTS staff(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT, department TEXT, username TEXT UNIQUE, password TEXT)""")
        cur.execute("""
        CREATE TABLE IF NOT EXISTS complaints(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT, department TEXT, complaint TEXT, category TEXT, priority TEXT,
            estimated_time TEXT, status TEXT, assigned_to TEXT)""")
        # registered complainants (new feature)
        cur.execute("""
        CREATE TABLE IF NOT EXISTS public_users(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            full_name TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL,
            created_at TEXT)""")

        existing = {row[1] for row in cur.execute("PRAGMA table_info(complaints)")}
        for col, col_type in [
            ("created_at", "TEXT"), ("due_date", "TEXT"),
            ("is_anonymous", "INTEGER DEFAULT 0"), ("attachment", "TEXT"),
            ("feedback_rating", "INTEGER"), ("feedback_comment", "TEXT"),
            ("confidence", "REAL"), ("user_id", "INTEGER"),
        ]:
            if col not in existing:
                cur.execute(f"ALTER TABLE complaints ADD COLUMN {col} {col_type}")
