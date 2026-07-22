"""
Logging SQLite des tickets traités par l'agent.
Même logique que le module d'événements de VoiceBotMA (auto-migration simple).
"""
import sqlite3
from datetime import datetime
from pathlib import Path

DB_PATH = Path("data/tickets.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS tickets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ticket_text TEXT NOT NULL,
    category TEXT,
    priority TEXT,
    category_confidence REAL,
    decision TEXT,           -- 'auto_reply' | 'escalated'
    response TEXT,
    created_at TEXT NOT NULL
);
"""


def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.execute(SCHEMA)
    return conn


def log_ticket(ticket_text: str, category: str, priority: str,
               category_confidence: float, decision: str, response: str):
    conn = get_connection()
    conn.execute(
        """INSERT INTO tickets
           (ticket_text, category, priority, category_confidence, decision, response, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (ticket_text, category, priority, category_confidence, decision,
         response, datetime.utcnow().isoformat()),
    )
    conn.commit()
    conn.close()


def get_recent_tickets(limit: int = 50):
    conn = get_connection()
    cur = conn.execute(
        "SELECT * FROM tickets ORDER BY id DESC LIMIT ?", (limit,)
    )
    columns = [c[0] for c in cur.description]
    rows = [dict(zip(columns, row)) for row in cur.fetchall()]
    conn.close()
    return rows
