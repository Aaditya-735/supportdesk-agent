"""Tools the agent is allowed to call.

Design rules (worth explaining in an interview):

1. The model only *asks* to call a tool. This code decides whether to run it.
2. Every argument is validated with Pydantic. The model's output is untrusted
   input, exactly like a form submitted by a stranger.
3. Tools never raise to the model. They return {"ok": False, "error": ...}
   so the model can explain the problem or ask the user for a fix.
4. Sensitive actions need proof: an order lookup needs the matching email,
   a cancellation needs the matching name.
"""

import secrets
import sqlite3
from datetime import date, datetime, timedelta, timezone

from pydantic import BaseModel, Field, ValidationError, field_validator

from app.core_logger import logger
from app.db import Database

PENDING_TTL_MINUTES = 10
SLOTS = ["10:00", "11:00", "12:00", "14:00", "15:00", "16:00"]


def today() -> date:
    """Wrapped in a function so tests can freeze the date."""
    return date.today()


def utcnow() -> datetime:
    """Wrapped in a function so tests can move the clock forward."""
    return datetime.now(timezone.utc)


# ---------- argument models (the contract for each tool) ----------

def _parse_date(value: str) -> str:
    try:
        return date.fromisoformat(value).isoformat()
    except ValueError:
        raise ValueError("date must be in YYYY-MM-DD format")


class OrderStatusArgs(BaseModel):
    order_id: str = Field(min_length=3, max_length=30)
    email: str = Field(min_length=3, max_length=120)

    @field_validator("order_id")
    @classmethod
    def _upper(cls, v: str) -> str:
        return v.strip().upper()

    @field_validator("email")
    @classmethod
    def _email(cls, v: str) -> str:
        v = v.strip().lower()
        if "@" not in v:
            raise ValueError("email must contain @")
        return v


class AvailabilityArgs(BaseModel):
    date: str

    @field_validator("date")
    @classmethod
    def _date(cls, v: str) -> str:
        return _parse_date(v)


class BookArgs(BaseModel):
    customer_name: str = Field(min_length=2, max_length=80)
    date: str
    time: str
    reason: str = Field(min_length=3, max_length=200)

    @field_validator("date")
    @classmethod
    def _date(cls, v: str) -> str:
        return _parse_date(v)

    @field_validator("time")
    @classmethod
    def _slot(cls, v: str) -> str:
        v = v.strip()
        if v not in SLOTS:
            raise ValueError(f"time must be one of {SLOTS}")
        return v


class CancelArgs(BaseModel):
    appointment_id: int = Field(gt=0)
    customer_name: str = Field(min_length=2, max_length=80)


# ---------- declarations sent to Gemini (plain dicts, SDK independent) ----------

TOOL_DECLARATIONS = [
    {
        "name": "get_order_status",
        "description": "Look up the status of a customer's order. Needs the order ID and the email used for the order.",
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {"type": "string", "description": "Order ID such as ORD-1001"},
                "email": {"type": "string", "description": "Email address on the order"},
            },
            "required": ["order_id", "email"],
        },
    },
    {
        "name": "check_availability",
        "description": "List free appointment slots on one date.",
        "parameters": {
            "type": "object",
            "properties": {
                "date": {"type": "string", "description": "Date in YYYY-MM-DD format"},
            },
            "required": ["date"],
        },
    },
    {
        "name": "request_booking",
        "description": "Propose an appointment for the customer to approve. This does NOT book anything: the customer must press a Confirm button. Call it once you have the name, date, time and reason.",
        "parameters": {
            "type": "object",
            "properties": {
                "customer_name": {"type": "string", "description": "Customer's full name"},
                "date": {"type": "string", "description": "Date in YYYY-MM-DD format"},
                "time": {"type": "string", "description": "Slot in HH:MM, one of 10:00, 11:00, 12:00, 14:00, 15:00, 16:00"},
                "reason": {"type": "string", "description": "Short reason for the visit"},
            },
            "required": ["customer_name", "date", "time", "reason"],
        },
    },
    {
        "name": "cancel_appointment",
        "description": "Cancel an existing appointment. Needs the appointment ID and the name it was booked under.",
        "parameters": {
            "type": "object",
            "properties": {
                "appointment_id": {"type": "integer", "description": "Appointment ID"},
                "customer_name": {"type": "string", "description": "Name the appointment was booked under"},
            },
            "required": ["appointment_id", "customer_name"],
        },
    },
]


# ---------- the tools themselves ----------

class Tools:
    def __init__(self, db: Database):
        self.db = db
        self._registry = {
            "get_order_status": (OrderStatusArgs, self.get_order_status),
            "check_availability": (AvailabilityArgs, self.check_availability),
            "request_booking": (BookArgs, self.request_booking),
            "cancel_appointment": (CancelArgs, self.cancel_appointment),
        }

    # -- dispatcher: the single door between the model and our code --
    def execute(self, name: str, args: dict, session_id: str | None = None) -> dict:
        entry = self._registry.get(name)
        if entry is None:
            return {"ok": False, "error": "unknown_tool", "message": f"No tool named {name}."}

        model, handler = entry
        try:
            parsed = model(**(args or {}))
        except ValidationError as exc:
            details = [
                f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()
            ]
            return {"ok": False, "error": "invalid_arguments", "details": details}
        except TypeError:
            return {"ok": False, "error": "invalid_arguments", "details": ["arguments must be an object"]}

        try:
            if name == "request_booking":
                return handler(parsed, session_id)
            return handler(parsed)
        except Exception:
            logger.exception("Tool %s crashed", name)
            return {"ok": False, "error": "internal_error", "message": "Something went wrong. Please try again later."}

    # -- orders --
    def get_order_status(self, a: OrderStatusArgs) -> dict:
        with self.db.connection() as conn:
            row = conn.execute(
                "SELECT * FROM orders WHERE order_id = ? AND lower(email) = ?",
                (a.order_id, a.email),
            ).fetchone()
        if row is None:
            # Same answer for "no such order" and "wrong email", so a stranger
            # cannot discover which order IDs exist.
            return {"ok": False, "error": "not_found",
                    "message": "No order matches that order ID and email."}
        return {"ok": True, "order_id": row["order_id"], "item": row["item"],
                "status": row["status"], "estimated_delivery": row["eta"]}

    # -- appointments --
    def _free_slots(self, day: str) -> list[str]:
        with self.db.connection() as conn:
            taken = {r["time"] for r in conn.execute(
                "SELECT time FROM appointments WHERE date = ? AND status = 'booked'", (day,))}
        return [s for s in SLOTS if s not in taken]

    @staticmethod
    def _date_problem(day: str) -> dict | None:
        d = date.fromisoformat(day)
        if d < today():
            return {"ok": False, "error": "date_in_past", "message": "That date has already passed."}
        if d.weekday() == 6:
            return {"ok": False, "error": "closed", "message": "We are closed on Sundays."}
        return None

    def check_availability(self, a: AvailabilityArgs) -> dict:
        problem = self._date_problem(a.date)
        if problem:
            return problem
        return {"ok": True, "date": a.date, "free_slots": self._free_slots(a.date)}

    def request_booking(self, a: BookArgs, session_id: str | None) -> dict:
        """Step 1: record a *proposed* booking. Nothing is booked yet."""
        if not session_id:
            return {"ok": False, "error": "no_session", "message": "Cannot start a booking without a session."}
        problem = self._date_problem(a.date)
        if problem:
            return problem
        if a.time not in self._free_slots(a.date):
            return {"ok": False, "error": "slot_taken", "message": "That slot is already booked.",
                    "free_slots": self._free_slots(a.date)}

        token = secrets.token_hex(4)  # 8 hex characters, unpredictable
        expires = utcnow() + timedelta(minutes=PENDING_TTL_MINUTES)
        with self.db.connection() as conn:
            conn.execute(
                "INSERT INTO pending_bookings (token, session_id, customer_name, date, time, reason, expires_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (token, session_id, a.customer_name.strip(), a.date, a.time, a.reason.strip(), expires.isoformat()),
            )
        return {
            "ok": True,
            "pending": True,
            "token": token,
            "summary": {"customer_name": a.customer_name.strip(), "date": a.date,
                        "time": a.time, "reason": a.reason.strip()},
            "expires_in_minutes": PENDING_TTL_MINUTES,
            "message": "NOT booked yet. The customer must press the Confirm button to finish.",
        }

    def confirm_booking(self, session_id: str, token: str) -> dict:
        """Step 2: commit a pending booking. Not a model tool: only the /confirm
        endpoint, triggered by the customer's button, calls this."""
        try:
            with self.db.connection() as conn:
                row = conn.execute(
                    "SELECT * FROM pending_bookings WHERE token = ? AND session_id = ?",
                    (token, session_id),
                ).fetchone()
                if row is None:
                    return {"ok": False, "error": "not_found", "message": "No pending booking found."}
                if row["used"]:
                    return {"ok": False, "error": "already_confirmed", "message": "This booking was already confirmed."}
                if datetime.fromisoformat(row["expires_at"]) < utcnow():
                    return {"ok": False, "error": "expired", "message": "This request expired. Please ask for the booking again."}

                cur = conn.execute(
                    "INSERT INTO appointments (customer_name, date, time, reason, created_at) VALUES (?, ?, ?, ?, ?)",
                    (row["customer_name"], row["date"], row["time"], row["reason"], self.db.now()),
                )
                conn.execute("UPDATE pending_bookings SET used = 1 WHERE token = ?", (token,))
                appointment_id = cur.lastrowid
        except sqlite3.IntegrityError:
            return {"ok": False, "error": "slot_taken",
                    "message": "Sorry, someone else booked that slot first. Please choose another time."}
        return {"ok": True, "appointment_id": appointment_id, "customer_name": row["customer_name"],
                "date": row["date"], "time": row["time"], "reason": row["reason"]}

    def cancel_appointment(self, a: CancelArgs) -> dict:
        with self.db.connection() as conn:
            row = conn.execute("SELECT * FROM appointments WHERE id = ?", (a.appointment_id,)).fetchone()
            if row is None or row["customer_name"].strip().lower() != a.customer_name.strip().lower():
                # Same message either way, for the same reason as orders.
                return {"ok": False, "error": "not_found",
                        "message": "No appointment matches that ID and name."}
            if row["status"] == "cancelled":
                return {"ok": False, "error": "already_cancelled", "message": "That appointment is already cancelled."}
            conn.execute("UPDATE appointments SET status = 'cancelled' WHERE id = ?", (a.appointment_id,))
        return {"ok": True, "appointment_id": a.appointment_id, "status": "cancelled",
                "date": row["date"], "time": row["time"]}