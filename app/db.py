"""SQLite storage.

A new connection is opened for every operation. FastAPI runs sync endpoints in
a thread pool, and SQLite connections must not be shared between threads, so
"one short-lived connection per operation" is the simplest safe pattern.
"""

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone

SCHEMA = """
CREATE TABLE IF NOT EXISTS orders (
    order_id TEXT PRIMARY KEY,
    email    TEXT NOT NULL,
    item     TEXT NOT NULL,
    status   TEXT NOT NULL,
    eta      TEXT
);

CREATE TABLE IF NOT EXISTS appointments (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    customer_name TEXT NOT NULL,
    date          TEXT NOT NULL,
    time          TEXT NOT NULL,
    reason        TEXT NOT NULL,
    status        TEXT NOT NULL DEFAULT 'booked',
    created_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS pending_bookings (
    token           TEXT PRIMARY KEY,
    session_id      TEXT NOT NULL,
    customer_name   TEXT NOT NULL,
    date            TEXT NOT NULL,
    time            TEXT NOT NULL,
    reason          TEXT NOT NULL,
    expires_at      TEXT NOT NULL,
    used            INTEGER NOT NULL DEFAULT 0);

-- The database itself refuses a second *active* booking for the same slot.
-- Checking "is it free?" in Python and then inserting is a race condition:
-- two requests can both see "free". A unique index closes that gap.
CREATE UNIQUE INDEX IF NOT EXISTS uniq_active_slot
    ON appointments(date, time) WHERE status = 'booked';
"""

SEED_ORDERS = [
    ("ORD-1001", "aaditya@example.com", "Wireless Headphones", "shipped", "2026-12-15"),
    ("ORD-1002", "riya@example.com", "Laptop Stand", "processing", "2026-12-18"),
    ("ORD-1003", "aaditya@example.com", "USB-C Hub", "delivered", "2026-12-08"),
]


class Database:
    def __init__(self, path: str):
        self.path = path
        with self.connection() as conn:
            conn.executescript(SCHEMA)
            if conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0] == 0:
                conn.executemany(
                    "INSERT INTO orders VALUES (?, ?, ?, ?, ?)", SEED_ORDERS
                )

    @contextmanager
    def connection(self):
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    @staticmethod
    def now() -> str:
        return datetime.now(timezone.utc).isoformat(timespec="seconds")
