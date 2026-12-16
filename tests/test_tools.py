import pytest

from tests.conftest import book
from app.tools import SLOTS, TOOL_DECLARATIONS, BookArgs, CancelArgs, OrderStatusArgs, AvailabilityArgs


# ---------- availability ----------

def test_availability_lists_all_slots_on_open_day(tools):
    r = tools.execute("check_availability", {"date": "2026-12-14"})
    assert r["ok"] and r["free_slots"] == SLOTS


def test_closed_on_sunday(tools):
    assert tools.execute("check_availability", {"date": "2026-12-20"})["error"] == "closed"


def test_past_date_rejected(tools):
    assert tools.execute("check_availability", {"date": "2026-12-01"})["error"] == "date_in_past"


@pytest.mark.parametrize("bad", ["tomorrow", "14-12-2026", "2026-13-40", ""])
def test_bad_date_format_rejected(tools, bad):
    r = tools.execute("check_availability", {"date": bad})
    assert r["error"] == "invalid_arguments"


# ---------- booking ----------

BOOK = {"customer_name": "Aaditya Gupta", "date": "2026-12-15", "time": "10:00", "reason": "Demo"}


def test_booking_succeeds_and_slot_disappears(tools):
    r = book(tools, BOOK)
    assert r["ok"] and r["appointment_id"] == 1
    free = tools.execute("check_availability", {"date": "2026-12-15"})["free_slots"]
    assert "10:00" not in free


def test_double_booking_is_refused(tools):
    book(tools, BOOK)
    r = book(tools, {**BOOK, "customer_name": "Someone Else"})
    assert r["error"] == "slot_taken" and "10:00" not in r["free_slots"]


def test_time_must_be_a_real_slot(tools):
    r = tools.execute("request_booking", {**BOOK, "time": "13:30"}, session_id="s")
    assert r["error"] == "invalid_arguments"


def test_missing_field_is_reported(tools):
    r = tools.execute("request_booking", {"date": "2026-12-15"}, session_id="s")
    assert r["error"] == "invalid_arguments"
    assert any("customer_name" in d for d in r["details"])


def test_cannot_book_in_the_past(tools):
    assert tools.execute("request_booking", {**BOOK, "date": "2026-12-01"}, session_id="s")["error"] == "date_in_past"


# ---------- cancelling ----------

def test_cancel_frees_the_slot(tools):
    book(tools, BOOK)
    r = tools.execute("cancel_appointment", {"appointment_id": 1, "customer_name": "aaditya gupta"})
    assert r["ok"]
    assert "10:00" in tools.execute("check_availability", {"date": "2026-12-15"})["free_slots"]
    # and the slot can be booked again
    assert book(tools, {**BOOK, "customer_name": "New Person"})["ok"]


def test_cancel_with_wrong_name_is_refused(tools):
    book(tools, BOOK)
    r = tools.execute("cancel_appointment", {"appointment_id": 1, "customer_name": "Mallory Hacker"})
    assert r["error"] == "not_found"


def test_cancel_unknown_id_looks_the_same_as_wrong_name(tools):
    book(tools, BOOK)
    wrong_name = tools.execute("cancel_appointment", {"appointment_id": 1, "customer_name": "Mallory Hacker"})
    unknown_id = tools.execute("cancel_appointment", {"appointment_id": 99, "customer_name": "Mallory Hacker"})
    assert wrong_name == unknown_id  # no information leak


def test_cancel_twice(tools):
    book(tools, BOOK)
    args = {"appointment_id": 1, "customer_name": "Aaditya Gupta"}
    tools.execute("cancel_appointment", args)
    assert tools.execute("cancel_appointment", args)["error"] == "already_cancelled"


def test_model_sending_float_id_is_accepted(tools):
    book(tools, BOOK)
    r = tools.execute("cancel_appointment", {"appointment_id": 1.0, "customer_name": "Aaditya Gupta"})
    assert r["ok"]


# ---------- orders ----------

def test_order_lookup_with_matching_email(tools):
    r = tools.execute("get_order_status", {"order_id": "ord-1001", "email": "Aaditya@Example.com"})
    assert r["ok"] and r["status"] == "shipped" and r["item"] == "Wireless Headphones"


def test_order_lookup_with_someone_elses_email_leaks_nothing(tools):
    wrong_email = tools.execute("get_order_status", {"order_id": "ORD-1001", "email": "riya@example.com"})
    no_such_order = tools.execute("get_order_status", {"order_id": "ORD-9999", "email": "riya@example.com"})
    assert wrong_email["error"] == "not_found"
    assert wrong_email == no_such_order


# ---------- dispatcher safety ----------

def test_unknown_tool(tools):
    assert tools.execute("delete_database", {})["error"] == "unknown_tool"


def test_arguments_that_are_not_an_object(tools):
    assert tools.execute("check_availability", "2026-12-14")["error"] == "invalid_arguments"


def test_crashing_tool_never_raises(tools, monkeypatch):
    def boom(self, a):
        raise RuntimeError("db exploded")
    monkeypatch.setattr(type(tools), "check_availability", boom)
    tools._registry["check_availability"] = (AvailabilityArgs, tools.check_availability)
    assert tools.execute("check_availability", {"date": "2026-12-15"})["error"] == "internal_error"


# ---------- declarations must match validation models ----------

@pytest.mark.parametrize("name,model", [
    ("get_order_status", OrderStatusArgs),
    ("check_availability", AvailabilityArgs),
    ("request_booking", BookArgs),
    ("cancel_appointment", CancelArgs),
])
def test_declaration_matches_pydantic_model(name, model):
    decl = next(d for d in TOOL_DECLARATIONS if d["name"] == name)["parameters"]
    assert set(decl["properties"]) == set(model.model_fields)
    assert set(decl["required"]) == {n for n, f in model.model_fields.items() if f.is_required()}
