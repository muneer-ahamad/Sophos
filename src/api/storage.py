
import json
import sqlite3

from pathlib import Path
from contextlib import contextmanager


ROOT = Path(__file__).resolve().parents[2]
DB_PATH = ROOT / "data" / "sophos.db"


@contextmanager
def connection():

    DB_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    conn = sqlite3.connect(
        DB_PATH,
        timeout=10
    )

    conn.row_factory = sqlite3.Row

    try:

        with conn:
            yield conn

    finally:

        conn.close()


def initialize_database():

    with connection() as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                history TEXT NOT NULL,
                last_sources TEXT NOT NULL,
                updated_at TEXT NOT NULL
                    DEFAULT CURRENT_TIMESTAMP
            )
        """)


def save_conversation(
    session_id,
    title,
    history,
    last_sources
):

    with connection() as conn:

        conn.execute("""
            INSERT INTO conversations
                (id, title, history, last_sources)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                history = excluded.history,
                last_sources = excluded.last_sources,
                updated_at = CURRENT_TIMESTAMP
        """, (
            session_id,
            title,
            json.dumps(history, ensure_ascii=False),
            json.dumps(last_sources, ensure_ascii=False)
        ))


def load_conversation(session_id):

    with connection() as conn:

        row = conn.execute("""
            SELECT * FROM conversations
            WHERE id = ?
        """, (session_id,)).fetchone()

    if row is None:
        return None

    result = dict(row)

    result["history"] = json.loads(
        result["history"]
    )

    result["last_sources"] = json.loads(
        result["last_sources"]
    )

    return result


def list_conversations():

    with connection() as conn:

        rows = conn.execute("""
            SELECT id, title, updated_at
            FROM conversations
            ORDER BY updated_at DESC
        """).fetchall()

    return [dict(row) for row in rows]


def remove_conversation(session_id):

    with connection() as conn:

        cursor = conn.execute("""
            DELETE FROM conversations
            WHERE id = ?
        """, (session_id,))

        return cursor.rowcount > 0
