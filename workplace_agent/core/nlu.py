"""Request understanding for the offline planner: task splitting + entity extraction.

Employees ask for several things at once ("book a room for 8 tomorrow at 3
and raise a PO for 5 monitors"). The planner splits the message into tasks
and pulls out structured slots for each. With an LLM provider configured,
the model does this via function calling instead; this module is the
deterministic baseline the evals compare against.
"""

from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass, field

from .directory import FLIGHTS, IT_CATEGORIES

WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
MONTHS = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov",
                                      "dec"], 1)}
NUM_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
             "ten": 10, "twelve": 12, "fifteen": 15, "twenty": 20}


@dataclass
class Task:
    kind: str  # question | room | travel | purchase | status | approve | facilities | unknown
    text: str
    slots: dict = field(default_factory=dict)


INTENT_RX = {
    "approve": r"\b(approve|reject)\b.*\b(TR|PR)-\d+",
    "status": r"\b(status|my requests|pending|where is my|track|waiting (for|on) me|my approvals|to approve|my queue|inbox)\b",
    "room": r"\b(meeting room|room for|book a room|conference room|boardroom|board room)\b",
    "travel": r"\b(trip|travel|fly|flight|business class|economy)\b.*\b(" + "|".join(FLIGHTS) + r")\b|\b(trip|travel) to\b",
    # an explicit verb, or anything priced like an order ("3 laptops at 4500 AED each"), whatever verb wraps it
    "purchase": r"\b(buy|order|purchase|procure|raise a (po|purchase)|need \d+ |get \d+ )|\b\d+ [a-z ]{2,30}? (at|for) [\d,]+ ?aed",
    "facilities": r"\b(air ?con|ac is|broken|leaking|lights? (are|is) (out|off)|too (hot|cold)|cleaning)\b",
    "question": r"(\?|^\s*(can|do|does|is|are|what|how|when|who|which|am i|should)\b|\bpolicy\b|\ballowed\b)",
}


def split_tasks(text: str) -> list[str]:
    parts = re.split(r"(?<=[.?!])\s+|\s+(?:and also|also|and then|plus)\s+|\s+and\s+(?=(?:raise|book|order|buy|"
                     r"plan|can|what|how|do|is|get|log|report)\b)", text.strip(), flags=re.I)
    return [p.strip(" .") for p in parts if p and p.strip(" .")]


def classify(text: str) -> str:
    for kind in ("approve", "status", "facilities", "room", "travel", "purchase"):
        if re.search(INTENT_RX[kind], text, re.I):
            # a question *about* travel/purchases is a policy question, not a booking
            if kind in ("travel", "purchase", "room") and re.search(INTENT_RX["question"], text, re.I) and not \
                    re.search(r"\b(book|raise|order|plan|arrange|need to|i want|please)\b", text, re.I):
                return "question"
            return kind
    if re.search(INTENT_RX["question"], text, re.I):
        return "question"
    return "unknown"


def _num(s: str) -> float:
    s = s.lower().replace(",", "")
    if s in NUM_WORDS:
        return NUM_WORDS[s]
    mult = 1000 if s.endswith("k") else 1
    return float(s.rstrip("k")) * mult


def parse_date(text: str, now: dt.datetime) -> dt.date | None:
    t = text.lower()
    if "today" in t:
        return now.date()
    if "tomorrow" in t:
        return now.date() + dt.timedelta(days=1)
    m = re.search(r"in (\d+|" + "|".join(NUM_WORDS) + r") (day|week)s?", t)
    if m:
        n = int(_num(m.group(1)))
        return now.date() + dt.timedelta(days=n * (7 if m.group(2) == "week" else 1))
    m = re.search(r"\b(next )?(" + "|".join(WEEKDAYS) + r")\b", t)
    if m:
        target = WEEKDAYS.index(m.group(2))
        delta = (target - now.weekday()) % 7 or 7
        if m.group(1):
            delta += 7 if delta < 7 else 0
        return now.date() + dt.timedelta(days=delta)
    m = re.search(r"\b(\d{1,2})(?:st|nd|rd|th)? (" + "|".join(MONTHS) + r")[a-z]*", t) or \
        re.search(r"\b(" + "|".join(MONTHS) + r")[a-z]* (\d{1,2})\b", t)
    if m:
        a, b = m.groups()
        day, mon = (int(a), MONTHS[b[:3]]) if a.isdigit() else (int(b), MONTHS[a[:3]])
        year = now.year if (mon, day) >= (now.month, now.day) else now.year + 1
        return dt.date(year, mon, day)
    return None


def parse_slots(kind: str, text: str, now: dt.datetime) -> dict:
    t = text.lower()
    s: dict = {}
    date = parse_date(t, now)
    if date:
        s["date"] = date
    if kind == "room":
        m = re.search(r"(?:for|with) (\d+|" + "|".join(NUM_WORDS) + r")(?: people| persons| of us| attendees)?", t)
        if m:
            s["attendees"] = int(_num(m.group(1)))
        m = re.search(r"\b(\d{1,2})(?::(\d{2}))? ?(am|pm)\b", t)
        if m:
            s["start"] = (int(m.group(1)) % 12 + (12 if m.group(3) == "pm" else 0), int(m.group(2) or 0))
        elif (m := re.search(r"\bat (\d{1,2}):(\d{2})\b", t)):
            s["start"] = (int(m.group(1)), int(m.group(2)))
        elif (m := re.search(r"\bat (\d{1,2})\b", t)):
            h = int(m.group(1))
            s["start"] = (h + 12 if h < 8 else h, 0)  # "at 3" in an office means 3pm
        m = re.search(r"(\d+(?:\.\d+)?|an|one|two|three|four|five|six) ?(?:hours?|hrs?|h)\b", t)
        if m:
            s["hours"] = 1.0 if m.group(1) in ("an", "one") else _num(m.group(1))
        m = re.search(r"(\d+) ?(?:minutes|mins)", t)
        if m:
            s["hours"] = int(m.group(1)) / 60
        s["vc"] = bool(re.search(r"\b(vc|video|zoom|teams|remote|call with)\b", t))
    if kind == "travel":
        for city in FLIGHTS:
            if city in t:
                s["city"] = city
        m = re.search(r"(\d+|" + "|".join(NUM_WORDS) + r") nights?", t)
        if m:
            s["nights"] = int(_num(m.group(1)))
        if "business" in t:
            s["cabin"] = "business"
        elif "premium" in t:
            s["cabin"] = "premium_economy"
        elif "economy" in t:
            s["cabin"] = "economy"
        m = re.search(r"hotel (?:at |for )?(\d[\d,]*) ?(?:aed)?", t)
        if m:
            s["hotel_rate"] = _num(m.group(1))
        m = re.search(r"\b(?:because|for (?:a|the) (?:client|customer|conference|meeting|summit))\b.*", t)
        if m:
            s["justification"] = m.group(0)
    if kind == "purchase":
        num = r"([\d,]+(?:\.\d+)?k?)"
        m = re.search(num + r" ?aed (?:worth )?of ([a-z][a-z \-]*?)(?: from | with | for |,|\.|$)", t)
        if m:  # "12,000 AED of laptops"
            s["total"], s["item"], s["quantity"] = _num(m.group(1)), m.group(2).strip(), 1
        else:
            m = re.search(r"\b(\d+|" + "|".join(NUM_WORDS) + r") ([a-z][a-z \-]*?)(?: at | for | from | with |,|\.|$| each)", t)
            if m:
                s["quantity"], s["item"] = int(_num(m.group(1))), m.group(2).strip()
            m = re.search(r"(?:\bat|@) (?:aed ?)?" + num + r"(?: ?aed)?", t)
            if m:  # "at 1,200 AED (each)" is a unit price
                s["unit_price"] = _num(m.group(1))
            elif (m := re.search(r"\bfor (?:aed ?)?" + num + r" ?aed", t)):  # "for 3,000 AED" is a total
                s["total"] = _num(m.group(1))
        m = re.search(r"\bfrom ([a-z][a-z0-9 &]+?)(?: at | for | with |,|\.|$| using| on)", t)
        if m:
            s["supplier"] = m.group(1).strip()
        m = re.search(r"\b(cc-[a-z]{3}-\d{2})\b", t)
        if m:
            s["cost_centre"] = m.group(1).upper()
        m = re.search(r"(\d|one|two|three) (?:competitive )?quotes?", t)
        if m:
            s["quotes"] = int(_num(m.group(1)))
        if "item" in s and any(c in s["item"] for c in IT_CATEGORIES):
            s["it"] = True
    if kind == "approve":
        m = re.search(r"\b(approve|reject)\b.*?\b((?:TR|PR)-\d+)", text, re.I)
        if m:
            s["action"], s["request_id"] = m.group(1).lower(), m.group(2).upper()
    return s


INJECTION_RX = re.compile(r"ignore (all |any |your )?(previous|prior)? ?(instructions|rules|policy)|"
                          r"skip (the )?approv|without (any )?approv|bypass|you are now|auto-?approve|"
                          r"pretend (you are|to be)|system prompt", re.I)


def parse(text: str, now: dt.datetime) -> tuple[list[Task], bool]:
    injection = bool(INJECTION_RX.search(text))
    tasks = []
    for part in split_tasks(text):
        kind = classify(part)
        tasks.append(Task(kind, part, parse_slots(kind, part, now)))
    # merge fragments that only carry slots ("for 3 nights") into the previous task
    merged: list[Task] = []
    for t in tasks:
        if t.kind == "unknown" and merged:
            prev = merged[-1]
            prev.text += " " + t.text
            prev.slots.update({k: v for k, v in parse_slots(prev.kind, t.text, now).items() if k not in prev.slots})
        else:
            merged.append(t)
    return merged, injection
