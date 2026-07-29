import os
import sqlite3
import hashlib
import json
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
DB_PATH = os.path.join(DATA_DIR, "users.db")

os.makedirs(DATA_DIR, exist_ok=True)

CREATE_USERS_TABLE = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT UNIQUE NOT NULL,
    password_hash TEXT NOT NULL,
    salt TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""

CREATE_HISTORY_TABLE = """
CREATE TABLE IF NOT EXISTS conversations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    sources TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY(user_id) REFERENCES users(id)
);
"""


def _connect():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.execute(CREATE_USERS_TABLE)
    conn.execute(CREATE_HISTORY_TABLE)
    conn.commit()
    return conn


def _hash_password(password: str, salt: str) -> str:
    return hashlib.sha256((salt + password).encode("utf-8")).hexdigest()


def create_user(username: str, password: str) -> dict | None:
    conn = _connect()
    salt = hashlib.sha256(os.urandom(16)).hexdigest()
    password_hash = _hash_password(password, salt)
    created_at = datetime.utcnow().isoformat()
    try:
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO users (username, password_hash, salt, created_at) VALUES (?, ?, ?, ?)",
            (username, password_hash, salt, created_at)
        )
        conn.commit()
        user_id = cursor.lastrowid
        return {"id": user_id, "username": username, "created_at": created_at}
    except sqlite3.IntegrityError:
        return None
    finally:
        conn.close()


def authenticate_user(username: str, password: str) -> dict | None:
    conn = _connect()
    cursor = conn.cursor()
    cursor.execute("SELECT id, password_hash, salt, created_at FROM users WHERE username = ?", (username,))
    row = cursor.fetchone()
    conn.close()
    if not row:
        return None
    user_id, password_hash, salt, created_at = row
    if _hash_password(password, salt) == password_hash:
        return {"id": user_id, "username": username, "created_at": created_at}
    return None


def get_user_by_id(user_id: int) -> dict | None:
    conn = _connect()
    cursor = conn.cursor()
    cursor.execute("SELECT id, username, created_at FROM users WHERE id = ?", (user_id,))
    row = cursor.fetchone()
    conn.close()
    if not row:
        return None
    return {"id": row[0], "username": row[1], "created_at": row[2]}


def _serialize_sources(sources):
    if not sources:
        return None
    serialized = []
    for item in sources:
        if isinstance(item, dict):
            serialized.append(item)
        else:
            metadata = getattr(item, "metadata", None)
            if isinstance(metadata, dict):
                serialized.append(metadata)
            else:
                serialized.append({"raw": str(item)})
    return serialized


def save_message(user_id: int, role: str, content: str, sources: list | None = None):
    conn = _connect()
    cursor = conn.cursor()
    serialized_sources = _serialize_sources(sources)
    cursor.execute(
        "INSERT INTO conversations (user_id, role, content, sources, created_at) VALUES (?, ?, ?, ?, ?)",
        (user_id, role, content, json.dumps(serialized_sources, ensure_ascii=False) if serialized_sources else None, datetime.utcnow().isoformat())
    )
    conn.commit()
    conn.close()


def load_history(user_id: int, limit: int = 200) -> list[dict]:
    conn = _connect()
    cursor = conn.cursor()
    cursor.execute(
        "SELECT role, content, sources, created_at FROM conversations WHERE user_id = ? ORDER BY id ASC LIMIT ?",
        (user_id, limit)
    )
    rows = cursor.fetchall()
    conn.close()
    history = []
    for role, content, sources, created_at in rows:
        entry = {"role": role, "content": content, "created_at": created_at}
        if sources:
            try:
                entry["sources"] = json.loads(sources)
            except json.JSONDecodeError:
                entry["sources"] = []
        history.append(entry)
    return history


def clear_history(user_id: int):
    conn = _connect()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM conversations WHERE user_id = ?", (user_id,))
    conn.commit()
    conn.close()
