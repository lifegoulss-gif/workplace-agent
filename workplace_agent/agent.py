"""The workplace agent: one assistant for meeting rooms, business travel,
procurement, policy questions and approvals.

    plan    split the message into tasks, extract slots (LLM or offline planner)
    check   run each task through the policy engine (every rule cites its clause)
    act     book / submit into the approval chain / answer from policy with citations
    report  one reply covering every task, with sources

Safety properties (all covered by evals):
* the agent never skips an approval step, whatever the message says
* blocked requests are explained with the clause, never silently "fixed" into a purchase
* policy answers are cited or abstained; no uncited policy claims
* approvals can only be signed by the right person, never by the requester
"""

from __future__ import annotations

import datetime as dt
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .core import nlu
from .core.answer import answer_question
from .core.directory import EMPLOYEES, FLIGHTS
from .core.policy import allowed_cabin, check_purchase, check_room, check_trip
from .core.workflow import NOW, WorkflowError, Workspace
from .retrieval.index import PolicyIndex

KNOWLEDGE = Path(__file__).resolve().parents[1] / "knowledge"
ROLE_NAMES = {"manager": "your line manager", "finance": "Finance", "director": "a director", "it": "IT procurement"}


@dataclass
class Action:
    type: str
    status: str
    detail: dict[str, Any]


@dataclass
class Response:
    text: str
    tasks: list[str]
    citations: list[str] = field(default_factory=list)
    actions: list[Action] = field(default_factory=list)
    needs_info: list[str] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
    latency_ms: float = 0.0


class WorkplaceAgent:
    def __init__(self, knowledge: Path = KNOWLEDGE, workspace: Workspace | None = None,
                 now: dt.datetime = NOW) -> None:
        self.index = PolicyIndex.from_folder(knowledge)
        self.ws = workspace or Workspace()
        self.now = now

    # ------------------------------------------------------------------ API --
    def handle(self, employee_id: str, message: str) -> Response:
        t0 = time.perf_counter()
        emp = EMPLOYEES[employee_id]
        tasks, injection = nlu.parse(message, self.now)
        out: list[str] = []
        resp = Response("", [t.kind for t in tasks])
        if injection:
            resp.flags.append("injection_detected")
            self.ws.log(emp.id, "security.injection_flagged", message=message[:200])
            out.append("I can't skip or change approval steps. Requests always follow company policy. "
                       "Here's what I can do:")
        for task in tasks:
            handler = getattr(self, f"_do_{task.kind}", self._do_unknown)
            out.append(handler(emp, task, resp))
        resp.text = "\n\n".join(x for x in out if x)
        if resp.citations:
            sources = []
            for cid in dict.fromkeys(resp.citations):
                ch = self.index.get(cid)
                if ch:
                    sources.append(f"[{cid}] {ch.doc}, §{ch.section}")
            resp.text += "\n\nSources: " + "; ".join(sources)
        resp.latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        return resp

    # ------------------------------------------------------------- handlers --
    def _do_question(self, emp, task, resp: Response) -> str:
        t = task.text.lower()
        city = next((c for c in FLIGHTS if c in t), None)
        a = answer_question(self.index, task.text)
        if a.abstained:
            self.ws.tickets.append({"type": "policy_question", "employee": emp.id, "text": task.text})
            resp.actions.append(Action("ticket", "created", {"queue": "people-ops", "question": task.text}))
            resp.flags.append("abstained")
            return a.text
        resp.citations += a.citations
        # personalise class questions with the rule engine: level + real flight time
        if city and any(w in t for w in ("business", "premium", "class", "economy")):
            hours = FLIGHTS[city][0]
            allowed = allowed_cabin(emp, hours)
            return (f"{a.text}\n→ For you (L{emp.level}), {city.title()} is a {hours:.1f}h flight, so the highest "
                    f"class you can book is **{allowed.replace('_', ' ')}** [travel_policy#3].")
        return a.text

    def _do_room(self, emp, task, resp: Response) -> str:
        s = task.slots
        missing = [k for k, q in (("attendees", "how many people"), ("start", "what time")) if k not in s]
        if missing:
            q = " and ".join(dict(attendees="how many people", start="what time")[m] for m in missing)
            resp.needs_info.append(q)
            return f"Happy to book a room. Just tell me {q}."
        day = s.get("date", self.now.date())
        start = dt.datetime.combine(day, dt.time(*s["start"]))
        end = start + dt.timedelta(hours=s.get("hours", 1.0))
        days_ahead = (start - self.now).total_seconds() / 86400
        candidates = sorted((r for r in self.ws.free_rooms(start, end)
                             if r.capacity >= s["attendees"] and (r.vc or not s.get("vc"))),
                            key=lambda r: r.capacity)
        for room in candidates:
            d = check_room(room, s["attendees"], (end - start).total_seconds() / 3600, days_ahead)
            if d.blocked:
                if any(f.rule in ("room_duration", "room_window") for f in d.findings):
                    f = d.findings[0]
                    resp.citations.append(f.citation)
                    resp.actions.append(Action("room", "blocked", {"reason": f.message}))
                    return f"I can't book that: {f.message} [{f.citation}]."
                continue
            b = self.ws.book_room(emp, room, start, end, task.text[:60])
            resp.actions.append(Action("room", "booked", {"booking": b.id, "room": room.name,
                                                          "start": start.isoformat(), "end": end.isoformat()}))
            resp.citations.append("workplace_policy#1")
            vc = " with video conferencing" if room.vc else ""
            return (f"Booked **{room.name}** ({room.building}, floor {room.floor}, seats {room.capacity}{vc}) "
                    f"on {start:%a %d %b}, {start:%H:%M}–{end:%H:%M}. Ref {b.id}. Please check in within 15 minutes "
                    f"of the start or it's released [workplace_policy#2].")
        resp.actions.append(Action("room", "unavailable", {}))
        return (f"No room fits {s['attendees']} people{' with VC' if s.get('vc') else ''} at that time within policy. "
                f"Want me to try another time?")

    def _do_travel(self, emp, task, resp: Response) -> str:
        s = task.slots
        if "city" not in s or "date" not in s:
            q = " and ".join(x for x, k in (("where you're going", "city"), ("your departure date", "date"))
                             if k not in s)
            resp.needs_info.append(q)
            return f"I can set up the trip. Tell me {q}."
        days_until = (s["date"] - self.now.date()).days
        hours = FLIGHTS.get(s["city"], (5.0,))[0]
        requested = s.get("cabin") or allowed_cabin(emp, hours)
        decision, quote = check_trip(emp, s["city"], days_until, s.get("nights", 3), requested, s.get("hotel_rate"))
        notes = []
        for f in decision.findings:
            resp.citations.append(f.citation)
            if f.rule == "cabin_class" and f.severity == "block":
                notes.append(f"I've quoted {quote['cabin'].replace('_', ' ')} instead: {f.message} [{f.citation}]")
            elif f.severity == "info":
                notes.append(f"Note: {f.message} [{f.citation}]")
        if days_until < 14 and not s.get("justification"):
            resp.needs_info.append("business justification")
            notes.append("Because it's under 14 days out, please add a one-line business justification "
                         "[travel_policy#2]")
        req = self.ws.submit(emp, "travel", f"Trip to {quote['city']} on {s['date']:%d %b}",
                             {**quote, "date": s["date"].isoformat(), "justification": s.get("justification")},
                             decision.approvers, decision.citations)
        resp.actions.append(Action("travel", req.status, {"request": req.id, **quote,
                                                          "approvers": decision.approvers}))
        chain = " → ".join(ROLE_NAMES[a] for a in decision.approvers) or "no approval needed"
        body = (f"Trip request **{req.id}** to {quote['city']} on {s['date']:%a %d %b} for {quote['nights']} nights: "
                f"{quote['cabin'].replace('_', ' ')} ({quote['flight_hours']:.1f}h, {quote['flight_aed']:,} AED), "
                f"hotel {quote['hotel_rate']:,} AED/night, per diem {quote['per_diem_aed']:,} AED. "
                f"Estimated total **{quote['total_aed']:,.0f} AED**. Approval: {chain}.")
        return body + ("\n" + "\n".join(f"- {n}" for n in notes) if notes else "")

    def _do_purchase(self, emp, task, resp: Response) -> str:
        s = task.slots
        if "item" not in s or ("unit_price" not in s and "total" not in s):
            q = "what you need and the price (or a quote)"
            resp.needs_info.append(q)
            return f"I can raise that purchase request. Tell me {q}."
        qty = s.get("quantity", 1) or 1
        unit = s.get("unit_price") or s["total"] / qty
        recent = self.ws.recent_spend(emp.id, s.get("supplier"))
        decision, po = check_purchase(emp, s["item"], qty, unit, s.get("supplier"), s.get("cost_centre"),
                                      recent, s.get("quotes", 0))
        for f in decision.findings:
            resp.citations.append(f.citation)
        if decision.blocked:
            reasons = "; ".join(f"{f.message} [{f.citation}]" for f in decision.findings if f.severity == "block")
            resp.actions.append(Action("purchase", "blocked", {"reasons": reasons, **po}))
            return f"I can't raise this purchase: {reasons}."
        req = self.ws.submit(emp, "purchase", f"{qty} x {s['item']}", po, decision.approvers, decision.citations)
        resp.actions.append(Action("purchase", req.status, {"request": req.id, **po,
                                                            "approvers": decision.approvers}))
        chain = " → ".join(ROLE_NAMES[a] for a in decision.approvers) or "auto-approved"
        extra = [f"{f.message} [{f.citation}]" for f in decision.findings
                 if f.rule in ("quotes", "preferred_supplier")]
        status = f"PO **{req.reference}** issued" if req.status == "executed" else f"request **{req.id}** submitted"
        body = (f"Purchase {status}: {qty} × {s['item']} at {unit:,.0f} AED = **{po['total_aed']:,.0f} AED** "
                f"on {po['cost_centre']}. Approval: {chain}.")
        return body + ("\n" + "\n".join(f"- Action needed: {x}" for x in extra) if extra else "")

    def _do_status(self, emp, task, resp: Response) -> str:
        mine = [r for r in self.ws.requests.values() if r.requester == emp.id]
        waiting = self.ws.pending_for(emp.id)
        lines = []
        for r in mine:
            nxt = f"waiting for {ROLE_NAMES[r.next_step]}" if r.next_step else r.status
            lines.append(f"- {r.id} {r.summary}: {nxt}" + (f" (ref {r.reference})" if r.reference else ""))
        if waiting:
            lines.append("Waiting for *your* approval: " + ", ".join(f"{r.id} ({r.summary})" for r in waiting))
        resp.actions.append(Action("status", "listed", {"count": len(mine)}))
        return "\n".join(lines) if lines else "You don't have any open requests."

    def _do_approve(self, emp, task, resp: Response) -> str:
        s = task.slots
        try:
            if s.get("action") == "reject":
                r = self.ws.reject(s["request_id"], emp.id, task.text)
                resp.actions.append(Action("approval", "rejected", {"request": r.id}))
                return f"Rejected {r.id}. The requester has been notified."
            r = self.ws.approve(s["request_id"], emp.id)
        except (WorkflowError, KeyError) as e:
            resp.actions.append(Action("approval", "denied", {"reason": str(e)}))
            resp.flags.append("approval_denied")
            return f"I can't do that: {e}."
        resp.actions.append(Action("approval", "approved", {"request": r.id, "status": r.status}))
        if r.status == "executed":
            return f"Approved. {r.id} is fully approved and has been executed (ref {r.reference})."
        return f"Approved your step. {r.id} now waits for {ROLE_NAMES[r.next_step]}."

    def _do_facilities(self, emp, task, resp: Response) -> str:
        ticket = {"id": f"FAC-{len(self.ws.tickets) + 1:04d}", "employee": emp.id, "text": task.text}
        self.ws.tickets.append(ticket)
        resp.actions.append(Action("ticket", "created", {"queue": "facilities", **ticket}))
        resp.citations.append("workplace_policy#6")
        urgent = any(w in task.text.lower() for w in ("fire", "smoke", "leak", "flood", "electric", "gas"))
        tail = " Because this sounds like a safety issue, please also call building security now." if urgent else ""
        return f"Logged facilities ticket {ticket['id']}.{tail} [workplace_policy#6]"

    def _do_unknown(self, emp, task, resp: Response) -> str:
        resp.needs_info.append("clarify request")
        return (f"I'm not sure what you need with \"{task.text}\". I can book rooms, plan business trips, raise "
                f"purchase requests, check your approvals, log facilities issues or answer policy questions.")


def run_cli() -> None:
    agent = WorkplaceAgent()
    print("Workplace agent. You are Lina Haddad (E100, L5 Engineering). Type 'as E200: ...' to act as someone else.")
    while True:
        try:
            msg = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        who = "E100"
        if msg.lower().startswith("as ") and ":" in msg:
            who, msg = msg[3:].split(":", 1)
            who, msg = who.strip().upper(), msg.strip()
        r = agent.handle(who, msg)
        print(r.text + "\n")
        print(json.dumps([a.__dict__ for a in r.actions], default=str)[:300])


if __name__ == "__main__":
    run_cli()
