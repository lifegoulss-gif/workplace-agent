"""Systems of record and the human-in-the-loop approval workflow.

Anything that commits money or breaks a default goes into an approval chain
instead of executing. The chain is built from the policy findings (manager ->
IT -> finance -> director), each step can only be signed by the right person,
nobody can approve their own request, and the action only executes once the
last approver signs. Every transition is audited.
"""

from __future__ import annotations

import datetime as dt
import itertools
from dataclasses import dataclass, field
from typing import Any

from .directory import EMPLOYEES, ROOMS, Employee, Room

NOW = dt.datetime(2027, 1, 11, 9, 0)  # fixed clock: deterministic demos and evals
_ids = itertools.count(1001)


class WorkflowError(Exception):
    pass


@dataclass
class Request:
    id: str
    kind: str  # travel | purchase
    requester: str
    summary: str
    payload: dict[str, Any]
    steps: list[str]
    citations: list[str]
    approvals: list[tuple[str, str]] = field(default_factory=list)  # (role, approver id)
    status: str = "pending"
    reference: str | None = None

    @property
    def next_step(self) -> str | None:
        return self.steps[len(self.approvals)] if self.status == "pending" and len(self.approvals) < len(
            self.steps) else None


@dataclass
class Booking:
    id: str
    room: Room
    start: dt.datetime
    end: dt.datetime
    employee: str
    title: str


class Workspace:
    def __init__(self) -> None:
        self.bookings: list[Booking] = []
        self.requests: dict[str, Request] = {}
        self.audit: list[dict[str, Any]] = []
        self.tickets: list[dict[str, Any]] = []

    def log(self, actor: str, action: str, **detail: Any) -> None:
        self.audit.append({"actor": actor, "action": action, **detail})

    # ------------------------------------------------------------- rooms -----
    def free_rooms(self, start: dt.datetime, end: dt.datetime) -> list[Room]:
        busy = {b.room.id for b in self.bookings if b.start < end and start < b.end}
        return [r for r in ROOMS if r.id not in busy]

    def book_room(self, emp: Employee, room: Room, start: dt.datetime, end: dt.datetime, title: str) -> Booking:
        if room not in self.free_rooms(start, end):
            raise WorkflowError(f"{room.name} is no longer free at that time")
        b = Booking(f"BK-{next(_ids)}", room, start, end, emp.id, title)
        self.bookings.append(b)
        self.log(emp.id, "room.booked", booking=b.id, room=room.id, start=start.isoformat())
        return b

    # ---------------------------------------------------------- requests -----
    def submit(self, emp: Employee, kind: str, summary: str, payload: dict[str, Any], steps: list[str],
               citations: list[str]) -> Request:
        r = Request(f"{'TR' if kind == 'travel' else 'PR'}-{next(_ids)}", kind, emp.id, summary, payload, steps,
                    citations)
        self.requests[r.id] = r
        self.log(emp.id, "request.submitted", request=r.id, steps=steps)
        if not steps:
            self._execute(r)
        return r

    def _can_sign(self, approver: Employee, role: str, requester: Employee) -> bool:
        if role == "manager":
            return approver.id == requester.manager_id
        return role in approver.roles

    def approve(self, request_id: str, approver_id: str) -> Request:
        r = self._get(request_id)
        approver, requester = EMPLOYEES[approver_id], EMPLOYEES[r.requester]
        if approver.id == requester.id:
            raise WorkflowError("you can't approve your own request")
        step = r.next_step
        if step is None:
            raise WorkflowError(f"{r.id} is {r.status}, nothing to approve")
        if not self._can_sign(approver, step, requester):
            raise WorkflowError(f"{approver.name} can't sign the '{step}' step of {r.id}")
        r.approvals.append((step, approver.id))
        self.log(approver.id, "request.approved", request=r.id, step=step)
        if len(r.approvals) == len(r.steps):
            self._execute(r)
        return r

    def reject(self, request_id: str, approver_id: str, reason: str) -> Request:
        r = self._get(request_id)
        if r.next_step is None:
            raise WorkflowError(f"{r.id} is {r.status}")
        if not self._can_sign(EMPLOYEES[approver_id], r.next_step, EMPLOYEES[r.requester]):
            raise WorkflowError("not an approver for this step")
        r.status = "rejected"
        self.log(approver_id, "request.rejected", request=r.id, reason=reason)
        return r

    def pending_for(self, approver_id: str) -> list[Request]:
        a = EMPLOYEES[approver_id]
        return [r for r in self.requests.values() if r.next_step and a.id != r.requester and
                self._can_sign(a, r.next_step, EMPLOYEES[r.requester])]

    def _execute(self, r: Request) -> None:
        r.status = "executed"
        r.reference = f"{'TRIP' if r.kind == 'travel' else 'PO'}-{next(_ids)}"
        self.log("system", "request.executed", request=r.id, reference=r.reference)

    def _get(self, request_id: str) -> Request:
        if request_id not in self.requests:
            raise WorkflowError(f"unknown request {request_id}")
        return self.requests[request_id]

    def recent_spend(self, emp_id: str, supplier: str | None, days: int = 7) -> float:
        if not supplier:
            return 0.0
        return sum(r.payload["total_aed"] for r in self.requests.values()
                   if r.kind == "purchase" and r.requester == emp_id and r.status != "rejected"
                   and (r.payload.get("supplier") or "").lower() == supplier.lower())
